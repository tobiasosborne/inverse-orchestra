"""Reproduce the original joint inventory and seal all anonymous low-string readings."""

import argparse
import resource
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.foundation import decode, load, observe, ordering
from experiments.foundation.candidates import LOW
from experiments.orchestral_evidence.listen import primary
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections import trained
from experiments.sections.views import VIEWS, Views
from orchestra.parts import PARTS
from symphony.score import Chair, Score

from .duet_data import dump
from .sections_audio import bsed
from .symphony_round import verify

FIRST = Path("outputs/symphony/beethoven-first")
SEAL = "f64b4631c66826460f31885cffdecdd31e6472c76407275e8fae7cf537fb2ac4"
ARMS = (
    "joint",
    "copy",
    "direct",
    "detector",
    "shuffled",
    "standalone",
    "sparse",
    "add",
    "remove",
    "full",
)


def copy_octaves(attacks):
    """A deliberately strong coupling assumption. Add a bass to every eligible cello."""
    current = list(attacks)
    for a in attacks:
        p = a.pitch - 12
        if a.part != 10 or not PARTS[11].low <= p <= PARTS[11].high:
            continue
        if not any(
            b.part == 11 and b.pitch == p and abs(a.start - b.start) < 0.067 for b in current
        ):
            current.append(replace(a, pitch=p, chair=Chair(11), source=-1))
    return tuple(sorted(current, key=ordering))


def array(attacks):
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
            for a in attacks
        ],
        dtype=float,
    ).reshape(-1, 9)


def approaches(path, attacks, blocks, model):
    obs = observe(path, attacks, blocks)
    yield "joint", attacks, None
    yield "copy", copy_octaves(attacks), None
    for name in ("direct", "detector", "shuffled", "sparse", "full"):
        yield name, *decode(obs, model, name)
    for edit in ("add", "remove"):
        yield edit, *decode(obs, model, edit=edit)
    yield "standalone", *decode(observe(path, attacks), model, "standalone")


@lru_cache(maxsize=1)
def assets(model, digest):
    return Views(), load(model, digest)


def run_one(job):
    path, key, out, model, digest = job
    start = time.monotonic()
    bank, fitted = assets(model, digest)
    blocks = [bank.load(view, key) for view in VIEWS]
    attacks = primary(blocks)[0]
    original = Score.load(FIRST / "predictions" / key / "joint" / "ledger.json")
    # The score desk assignment happened after the joint detector.
    if Counter(attacks) != Counter(replace(a, chair=Chair(a.part)) for a in original.attacks):
        raise ValueError("Joint reader no longer reproduces the sealed attacks")
    evidence_time = time.monotonic()
    rows = {}
    audit = {}
    for name, notes, report in approaches(path, attacks, blocks, fitted):
        if any(a.part in LOW for a in set(notes) - set(attacks)) and name == "remove":
            raise ValueError("Unexpected addition in deletion control")
        if tuple(a for a in notes if a.part not in LOW) != tuple(
            a for a in attacks if a.part not in LOW
        ):
            raise ValueError("Changed an unrelated section")
        rows[name] = array(notes)
        if report is not None:
            audit[name] = report
    if set(rows) != set(ARMS):
        raise ValueError("Incomplete comparison")
    np.savez_compressed(out / (key + ".npz"), **rows)
    dump(out / (key + ".json"), audit)
    return {
        "joint_seconds": evidence_time - start,
        "edit_seconds": time.monotonic() - evidence_time,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def run(model, digest, dest, workers):
    bank = Views()
    load(model, digest)
    keys = verify(FIRST, SEAL, archived=True)
    by_hash = {file_sha256(p): p for p in bsed()}
    if keys != sorted(by_hash):
        raise ValueError("Incomplete Beethoven observations")
    inputs = [
        Path(__file__),
        Path("benchmarks/symphony-first-seals.json"),
        Path("scripts/duet_data.py"),
        Path("scripts/sections_audio.py"),
        Path("scripts/symphony_round.py"),
        Path("orchestra/evidence.py"),
        Path("orchestra/parts.py"),
        Path("symphony/score.py"),
        FIRST / "seal.json",
        FIRST / "freeze.json",
        trained.RECORD,
        trained.PROFILE / "refit.npz",
        trained.WEIGHTS,
        trained.RECEIPT,
        trained.MODEL,
        model,
    ]
    for package in ("foundation", "sections", "orchestral_evidence", "polyphony", "provenance"):
        inputs.extend(Path("experiments", package).glob("*.py"))
    folder = dest / "predictions"
    outputs = [dest / "resource.json"]
    for key in keys:
        inputs.extend(
            [
                by_hash[key],
                FIRST / "predictions" / key / "joint" / "ledger.json",
                *(bank.path(v, key) for v in VIEWS),
            ]
        )
        outputs.extend([folder / (key + ext) for ext in (".npz", ".json")])
    lock = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=outputs,
        output_dirs=[folder],
        settings={
            "workers": workers,
            "methods": ARMS,
            "primary": "full",
            "baseline": SEAL,
            "model": digest,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    print("Freeze", lock.freeze_digest, flush=True)
    folder.mkdir()
    start = time.monotonic()
    jobs = [(by_hash[key], key, folder, model, digest) for key in keys]
    with ProcessPoolExecutor(workers) as pool:
        stats = list(pool.map(run_one, jobs))
    dump(dest / "resource.json", {"seconds": time.monotonic() - start, "jobs": stats})
    seal = lock.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Prediction seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("digest")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    run(args.model, args.digest, args.out, args.workers)
