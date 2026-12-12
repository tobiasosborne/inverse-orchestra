"""One-way prediction for an orchestral comparison with externally retained digests."""

import argparse
import json
import resource
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.trained import (
    MODEL,
    RECEIPT,
    RECORD,
    WEIGHTS,
    load,
)
from experiments.sections.trained import PROFILE as TRAINING_DIR
from experiments.sections.views import VIEWS, Views
from symphony.quantize import arrange
from symphony.transcribe import (
    ARMS,
    PROFILE,
    RANKER,
    THRESHOLD,
    UNISON,
    clock_for,
    edition,
    notes_by_method,
)

from .duet_data import dump
from .sections_audio import bsed


def sources():
    files = [
        Path("benchmarks/symphony-first.md"),
        Path("scripts/models.sha256"),
        Path("scripts/symphony_round.py"),
        Path("scripts/sections_audio.py"),
        Path("scripts/duet_data.py"),
        Path("symphony/score.py"),
        Path("symphony/quantize.py"),
        Path("symphony/desks.py"),
        Path("symphony/transcribe.py"),
        Path("orchestra/listen.py"),
        Path("orchestra/parts.py"),
        Path("orchestra/notation.py"),
        Path("orchestra/evidence.py"),
        Path("orchestra/pulse.py"),
        Path("experiments/duet/pulse.py"),
        MODEL,
        RECEIPT,
        WEIGHTS,
        RECORD,
        TRAINING_DIR / "refit.npz",
        RANKER,
    ]
    for directory in (
        "experiments/sections",
        "experiments/conductor",
        "experiments/metre",
        "experiments/provenance",
    ):
        files.extend(sorted(Path(directory).glob("*.py")))
    # Concert MusicXML and score MIDI are the first predictions. Page
    # breaking and PDF typography can be revised independently afterwards.
    files.extend(
        Path("symphony/engraving") / (k + ".py")
        for k in (
            "_files",
            "_audit",
            "pitch",
            "rhythm",
            "tempo",
            "__init__",
            "musicxml",
            "xml_audit",
            "midi",
            "midi_audit",
        )
    )
    return files


@lru_cache(maxsize=1)
def inputs():
    return Views()


@lru_cache(maxsize=1)
def networks(digest):
    return load(digest)


def run_one(job):
    key, root, profile = job
    start = time.monotonic()
    blocks = [inputs().load(view, key) for view in VIEWS]
    model = networks(profile)
    remaining = set(ARMS)
    errors = {}

    def failure(arm, exc):
        errors[arm] = repr(exc)
        dump(
            root / key / arm / "attempt.json",
            {"audio": key, "method": arm, "failure": repr(exc), "trace": traceback.format_exc()},
        )

    try:
        for arm, notes in notes_by_method(blocks, *model):
            try:
                path = root / key / arm
                clock = clock_for(blocks[0], notes)
                score = arrange(notes, clock)
                report = edition(score, path)
                dump(
                    path / "attempt.json",
                    {"audio": key, "method": arm, "clock": clock.as_dict(), **report},
                )
            except Exception as exc:  # noqa: BLE001 - individual errors are part of the frozen result
                failure(arm, exc)
            remaining.remove(arm)
    except Exception as exc:  # noqa: BLE001 - preserve preceding arms if evidence fusion fails
        for arm in sorted(remaining):
            failure(arm, exc)
    return {
        "failed": errors,
        "seconds": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def run(paths, dest, workers, profile=PROFILE):
    if dest.exists():
        raise FileExistsError("Preserve earlier predictions")
    files = sources()
    networks(profile)
    bank = inputs()
    keys = {}
    for path in paths:
        h = file_sha256(path)
        if h in keys:
            raise ValueError("Repeated audio")
        keys[h] = path
        files.append(path)
        files.extend(bank.path(v, h) for v in VIEWS)
    if not keys:
        raise ValueError("No audio to transcribe")
    root = dest / "predictions"
    reports = [root / k / arm / "attempt.json" for k in keys for arm in ARMS]
    manifest = begin_run(
        Path.cwd(),
        dest,
        inputs=files,
        outputs=[*reports, dest / "resource.json"],
        output_dirs=[root],
        settings={
            "audio": sorted(keys),
            "methods": list(ARMS),
            "primary": "joint",
            "profile": profile,
            "threshold": THRESHOLD,
            "double": UNISON,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    print("Freeze", manifest.freeze_digest, flush=True)
    jobs = [(h, root, profile) for h in sorted(keys)]
    start = time.monotonic()
    stats = {}
    with ProcessPoolExecutor(min(len(paths), workers)) as pool:
        for (h, _, _), report in zip(jobs, pool.map(run_one, jobs), strict=True):
            stats[h] = report
            print(
                "Decoded",
                len(stats),
                h[:12],
                round(time.monotonic() - start, 1),
                report["failed"],
                flush=True,
            )
    dump(
        dest / "resource.json",
        {"jobs": stats, "workers": min(workers, len(paths)), "seconds": time.monotonic() - start},
    )
    seal = manifest.seal()
    verify(dest, seal)
    print("Prediction seal", seal, flush=True)
    return seal


def verify(dest, seal, *, archived=False):
    if archived:
        from experiments.provenance.history import verify_history

        verify_history(Path.cwd(), dest, seal)
    else:
        verify_run(Path.cwd(), dest, seal)
    params = json.loads((dest / "freeze.json").read_text())["settings"]
    if tuple(params["methods"]) != ARMS:
        raise ValueError("Unexpected methods")
    for h in params["audio"]:
        for arm in ARMS:
            root = dest / "predictions" / h / arm
            r = json.loads((root / "attempt.json").read_text())
            if r["audio"] != h or r["method"] != arm:
                raise ValueError("Prediction and evidence disagree")
            if "failure" not in r:
                names = {"score.mid", "ledger.json", "concert.musicxml", "notes.csv"}
                if r["digests"] != {n: file_sha256(root / n) for n in names}:
                    raise ValueError("Missing or altered edition")
    return params["audio"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bsed", action="store_true")
    p.add_argument("--workers", type=int, default=5, choices=range(1, 13))
    p.add_argument(
        "--profile",
        default=PROFILE,
        help="SHA-256 printed by scripts.sections_fit for your trusted local model",
    )
    p.add_argument("files", type=Path, nargs="*")
    args = p.parse_args()
    run((bsed() if args.bsed else []) + args.files, args.out, args.workers, args.profile)
