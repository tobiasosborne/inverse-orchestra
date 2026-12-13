"""Estimate one studio per recording on fixed, early training passages."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from experiments.acoustics.loss import read_audio

from .acoustics_common import ROOT, finish, freeze, verified
from .acoustics_fit import calibrate, methods
from .acoustics_recording import REAL, load_take

FITTED = ROOT / "recording-fit"


def solve(job):
    files, out, entry, arm, settings = job
    name = entry["name"]
    pairs = []
    for j in range(len(entry["train"])):
        take = load_take(files / name / f"dry{j}.npz")
        if take.score_sha256 != entry["score_sha256"]:
            raise ValueError("Stale training synthesis")
        last = take.origin + take.samples + round(4.3 * take.sample_rate)
        if last > round(entry["test"][0][0] * take.sample_rate):
            raise ValueError("Calibration overlaps evaluation context")
        target = read_audio(entry["audio"], take.sample_rate, take.origin, take.samples)
        pairs.append((take, target))
    fit = calibrate(pairs, settings, arm, out / name)
    print(
        name, arm, fit.evaluations, round(fit.initial_cost, 5), round(fit.final_cost, 5), flush=True
    )


def train(material, material_seal, dest, workers, rounds):
    checked = verified(material, material_seal)
    files = material / "files"
    panel = json.loads((files / "index.json").read_text())
    inputs = [material / "seal.json", *map(Path, checked), *[Path(e["audio"]) for e in panel]]
    arms = methods(rounds)
    expected = [
        f"{e['name']}/{arm}{suffix}"
        for e in panel
        for arm in arms
        for suffix in (".json", ".trace.json")
    ]
    run = freeze(
        dest,
        inputs,
        expected,
        scripts=["fit", "recording", "real_fit"],
        settings={
            "training": material_seal,
            "workers": workers,
            "arms": {k: asdict(s) for k, s in arms.items()},
        },
    )
    jobs = [
        (files, dest / "files", entry, arm, settings)
        for entry in panel
        for arm, settings in arms.items()
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(solve, jobs))
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material_seal")
    parser.add_argument("--material", type=Path, default=REAL)
    parser.add_argument("--dest", type=Path, default=FITTED)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    train(args.material, args.material_seal, args.dest, args.workers, args.rounds)
