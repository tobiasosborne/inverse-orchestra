"""Render every declared command and save its actual acoustic response before release."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from experiments.cantabile import Cantabile
from experiments.cantabile.assess import METHODS, PITCHES, SECONDS, SEED, forecast
from experiments.cantabile.source import HOME
from experiments.cantabile.voice import DYNAMICS, ROLES, VOWELS
from experiments.provenance import begin_run, file_sha256, verify_run

BANK = HOME / "bank"
RUN = HOME / "first"


@lru_cache(maxsize=1)
def model(path, digest):
    return Cantabile(path, digest)


def row(job):
    path, digest, role, pitch = job
    bank = model(path, digest)
    responses = []
    checksums = []
    for vowel, dynamic in product(VOWELS, range(len(DYNAMICS))):
        values, hashes = forecast(bank, role, pitch, vowel, dynamic, receipts=True)
        responses.append(values)
        checksums.append(hashes)
    return np.stack(responses), np.stack(checksums)


def predict(bank, seal, dest, workers):
    verify_run(Path.cwd(), bank, seal)
    path = bank / "voice.npz"
    digest = file_sha256(path)
    grid = dest / "grid.npz"
    receipt = dest / "support.json"
    commands = {
        "roles": ROLES,
        "pitches": list(PITCHES),
        "vowels": VOWELS,
        "dynamic": DYNAMICS.tolist(),
        "seed": SEED,
        "seconds": SECONDS,
        "methods": METHODS,
    }
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            Path(__file__),
            bank / "seal.json",
            path,
            "scripts/cantabile_fit.py",
            "scripts/cantabile_grade.py",
            "benchmarks/cantabile.md",
            "benchmarks/cantabile-decision.md",
            *Path("experiments/cantabile").glob("*.py"),
            *Path("experiments/library").glob("*.py"),
            *Path("symphony/performance").glob("*.py"),
        ],
        outputs=[grid, receipt],
        settings={"fit_seal": seal, "commands": commands},
    )
    jobs = [(path, digest, r, k) for r, k in product(ROLES, PITCHES)]
    values = []
    signatures = []
    with ProcessPoolExecutor(workers) as pool:
        for i, (response, hashes) in enumerate(pool.map(row, jobs), 1):
            values.append(response)
            signatures.append(hashes)
            if i % 10 == 0:
                print("rendered", i, "of", len(jobs), flush=True)
    layout = (len(ROLES), len(PITCHES), len(VOWELS), len(DYNAMICS), len(METHODS))
    values = np.stack(values).reshape(*layout, -1)
    signatures = np.stack(signatures).reshape(layout)
    with grid.open("xb") as f:
        np.savez_compressed(f, profiles=values, waveform_sha256=signatures)
    summary = {
        "commands": commands,
        "signals": int(signatures.size),
        "missing": [int(x) for x in (~np.isfinite(values[..., 0])).sum(axis=(0, 1, 2, 3))],
        "absent_vibrato_measurement": [
            int(x) for x in (~np.isfinite(values[..., -4])).sum(axis=(0, 1, 2, 3))
        ],
    }
    with receipt.open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    verify_run(Path.cwd(), bank, seal)
    sig = trial.seal()
    verify_run(Path.cwd(), dest, sig)
    print("Grid", file_sha256(grid), "seal", sig, flush=True)
    print("Signals", summary["signals"], "missing", summary["missing"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_seal")
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    args = parser.parse_args()
    predict(args.bank, args.fit_seal, args.out, args.workers)
