"""Freeze the anonymous long clock challenge and seal the ranked readings."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.longform import analyze
from experiments.provenance import begin_run, file_sha256, verify_run

from .duet_data import dump

FIRST = Path("outputs/symphony/mahler-first")
FIRST_SEAL = "75838557f78e2ad1299107eaa2aa83ddd1110908c135af39da310e9aeb83aa54"
FEATURE = Path("runs/mahler/2.npz")
WAVEFORM = Path("data/mahler/2.mp3")
DEST = Path("outputs/longform/round1")
ARMS = ("joint", "single")
LIMIT = 8


def ledgers():
    sha = file_sha256(WAVEFORM)
    with np.load(FEATURE) as d:
        if str(d["sha256"]) != sha:
            raise ValueError("Listening features and recording disagree")
    seal = FIRST / "seal.json"
    if file_sha256(seal) != FIRST_SEAL:
        raise ValueError("Changed first prediction seal")
    recorded = json.loads(seal.read_text())["outputs"]
    result = {}
    for arm in ARMS:
        path = FIRST / "predictions" / sha / arm / "ledger.json"
        if recorded[str(path)] != file_sha256(path):
            raise ValueError("Changed first attack ledger")
        result[arm] = path
    return result


def sources():
    files = [
        WAVEFORM,
        FEATURE,
        FIRST / "seal.json",
        Path("benchmarks/longform.md"),
        Path("scripts/longform_round.py"),
        Path("scripts/duet_data.py"),
        Path("experiments/duet/pulse.py"),
        Path("experiments/duet/score.py"),
        Path("experiments/quartet/clock.py"),
    ]
    for directory in ("longform", "conductor", "metre", "provenance"):
        files.extend(sorted((Path("experiments") / directory).glob("*.py")))
    return files


def solve(job):
    ledger, folder = job
    attacks = json.loads(ledger.read_text())["attacks"]
    notes = np.array([(x["start"], x["end"], x["pitch"], x["chair"]["section"]) for x in attacks])
    with np.load(FEATURE) as data:
        d = {k: data[k] for k in ("beat", "env")}
    start = time.monotonic()
    ranked, diagnostics = analyze(d, notes, limit=LIMIT)
    dump(folder / "clock.json", ranked[0].as_dict())
    dump(folder / "alternatives.json", [c.as_dict() for c in ranked])
    dump(folder / "diagnostics.json", diagnostics)
    return {
        "elapsed_seconds": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "bars": len(ranked[0].meters),
        "initial_meter": ranked[0].meters[0],
        "pickup": ranked[0].pickup,
        "sha256": file_sha256(folder / "clock.json"),
    }


def run(dest):
    ledgers_by_arm = ledgers()
    expected = [
        dest / arm / f
        for arm in ARMS
        for f in ("clock.json", "alternatives.json", "diagnostics.json")
    ]
    record = begin_run(
        Path.cwd(),
        dest,
        inputs=[*sources(), *ledgers_by_arm.values()],
        outputs=[*expected, dest / "resources.json"],
        settings={
            "primary": "joint/clock.json",
            "control": "single/clock.json",
            "limit": LIMIT,
            "first_seal": FIRST_SEAL,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    print("Freeze", record.freeze_digest, flush=True)
    jobs = [(ledgers_by_arm[arm], dest / arm) for arm in ARMS]
    with ProcessPoolExecutor(len(jobs)) as executor:
        resources = dict(zip(ARMS, executor.map(solve, jobs), strict=True))
    dump(dest / "resources.json", resources)
    seal = record.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Seal", seal)
    for k, v in resources.items():
        print(k, v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    run(args.dest)
