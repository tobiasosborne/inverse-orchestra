"""Development checks of the long-movement evidence boundary. No reference inputs."""

import argparse
import gzip
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.orchestral_evidence import dependencies, listen
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.trained import load
from experiments.sections.views import VIEWS, Views
from symphony.transcribe import PROFILE, notes_by_method

CASES = {"neutral": ("neutral", 36), "seams": ("neutral", 49), "tuning": ("recording", 36)}
MOVE = Path("data/mahler/2.mp3")


def numeric(events):
    return np.array(
        [
            (
                a.start,
                a.end,
                a.pitch,
                a.part,
                a.chair.desk,
                a.velocity,
                a.confidence,
                a.affinity,
                a.source,
            )
            for a in events
        ]
    ).reshape(-1, 9)


def run(job):
    name, root, path, key = job
    mode, seconds = CASES[name]
    torch.set_num_threads(1)
    cache = Views()
    views = [cache.load(v, key) for v in VIEWS]
    tick = time.perf_counter()
    result = listen(views, path, cache=cache, tuning=mode, window_s=seconds)
    elapsed = time.perf_counter() - tick
    audit = result.audit
    with np.load(root / "baseline.npz") as reference:
        if not np.array_equal(numeric(result.joint), reference["joint"]):
            raise ValueError("Primary attack records changed")
    payload = json.dumps(audit, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    (root / (name + ".json.gz")).write_bytes(gzip.compress(payload, compresslevel=2, mtime=0))
    np.savez_compressed(
        root / (name + ".npz"),
        **{k: numeric(getattr(result, k)) for k in ("joint", "retimed", "alternative")},
        scores=np.array([r["scores"] for r in audit["alternative"]["proposals"]]),
    )
    return name, {
        "listen_seconds": elapsed,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "coverage": audit["coverage"],
        "tuning": audit["tuning"],
        "mono": audit["mono"],
        "raw": {k: audit[k]["raw"] for k in ("joint", "alternative")},
        "status": {k: audit[k]["outcomes"] for k in ("joint", "alternative")},
        "restored_directions": len(audit["alternative"]["added_links"]),
    }


def changes(first, other):
    def index(rows):
        # Unpitched hits have no proposal ID. Their unchanged onset identifies them.
        return {(*row[[2, 3, 4, 8]], row[0] if row[8] < 0 else None): row for row in rows}

    a, b = index(first), index(other)
    common = a.keys() & b.keys()
    delta = np.array([abs(a[k] - b[k]) for k in common]).reshape(-1, 9)
    return {
        "removed": len(a.keys() - common),
        "added": len(b.keys() - common),
        "common": len(common),
        "max_onset_s": float(delta[:, 0].max(initial=0)),
        "max_end_s": float(delta[:, 1].max(initial=0)),
        "end_over_1ms": int((delta[:, 1] > 0.001).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--run", type=Path, default=Path("runs/orchestral-evidence/movement"))
    parser.add_argument(
        "--report", type=Path, default=Path("outputs/orchestral-evidence/measurements.json")
    )
    args = parser.parse_args()
    root = args.run
    if args.report.exists():
        parser.error("Choose a new report and run directory.")
    key = file_sha256(MOVE)
    cache = Views()
    stamp = begin_run(
        Path.cwd(),
        root,
        inputs=[MOVE, *dependencies(cache, key), Path(__file__), "symphony/transcribe.py"],
        outputs=[
            root / "baseline.npz",
            *(root / (k + ext) for k in CASES for ext in (".json.gz", ".npz")),
        ],
        settings={"cases": CASES, "audio_sha256": key},
    )
    views = [cache.load(v, key) for v in VIEWS]
    original = next(
        tuple(items) for name, items in notes_by_method(views, *load(PROFILE)) if name == "joint"
    )
    np.savez_compressed(root / "baseline.npz", joint=numeric(original))
    print("baseline", len(original), stamp.freeze_digest, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        report = dict(pool.map(run, ((name, root, MOVE, key) for name in CASES)))
    seal = stamp.seal()
    verify_run(Path.cwd(), root, seal)
    for name in ("seams", "tuning"):
        with np.load(root / "neutral.npz") as a, np.load(root / (name + ".npz")) as b:
            for variant in ("retimed", "alternative"):
                report[name][variant] = changes(a[variant], b[variant])
            report[name]["score_delta"] = float(np.max(abs(a["scores"] - b["scores"])))
    report.update(seal=seal, primary_equal=len(original), audio_sha256=key)
    args.report.parent.mkdir(exist_ok=True, parents=True)
    with args.report.open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
    print("seal", seal)
    for variant in ("retimed", "alternative"):
        seam = report["seams"][variant]
        if (
            seam["added"]
            or seam["removed"]
            or max(seam["max_onset_s"], seam["max_end_s"]) > 1 / 16000
        ):
            raise ValueError(f"{variant} changed across seams")


if __name__ == "__main__":
    main()
