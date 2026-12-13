"""Fit static profiles from the calibration score and its training mixes alone."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from experiments.acoustics import Search, dry, fit_many
from experiments.acoustics.controls import shift_target
from experiments.acoustics.loss import read_audio
from symphony.score import Score

from .acoustics_common import CASES, ROOT, config, dump, finish, freeze, stats, verified


def methods(rounds=5, chairs=8):
    common = Search(rounds=rounds, max_chairs=chairs)
    return {
        "joint": common,
        "sham": common,
        "fixed": replace(common, objective="hybrid"),
        "spectral": replace(common, objective="spectral"),
        "signed": replace(common, objective="signed"),
        "chairs": replace(common, fit_room=False),
        "room": replace(common, max_chairs=0),
        "recorder": replace(common, max_chairs=0, fit_room=False),
    }


def calibrate(pairs, settings, arm, dest):
    """No target is passed to the profile writer or replay code."""
    if arm == "sham":
        pairs = [(take, shift_target(target)) for take, target in pairs]
    start = time.monotonic()
    report = fit_many(pairs, settings=settings)
    report.profile.save(dest / (arm + ".json"))
    dump(
        dest / (arm + ".trace.json"),
        {
            **report.as_dict(),
            "elapsed_s": time.monotonic() - start,
            **stats(),
        },
    )
    return report


def solve(job):
    files, out, case, arm, settings = job
    score = Score.load(files / "scores" / "calls.json")
    take = dry(score, config())
    samples = read_audio(files / case / "calls.wav", take.sample_rate, take.origin, take.samples)
    result = calibrate([(take, samples)], settings, arm, out / case)
    print(
        case,
        arm,
        result.evaluations,
        round(result.initial_cost, 6),
        round(result.final_cost, 6),
        flush=True,
    )


def train(material, material_seal, dest, workers, rounds):
    verified(material, material_seal)
    files = material / "files"
    inputs = [material / "seal.json", files / "scores" / "calls.json"]
    inputs.extend(files / case / "calls.wav" for case in CASES)
    arms = methods(rounds)
    expected = [
        f"{case}/{arm}{suffix}"
        for case in CASES
        for arm in arms
        for suffix in (".json", ".trace.json")
    ]
    run = freeze(
        dest,
        inputs,
        expected,
        scripts=["fit"],
        settings={
            "training": "calls",
            "material": material_seal,
            "workers": workers,
            "arms": {k: asdict(s) for k, s in arms.items()},
            "config": config().to_dict(),
        },
    )
    jobs = [
        (files, dest / "files", case, arm, settings)
        for arm, settings in arms.items()
        for case in CASES
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(solve, jobs))
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material_seal")
    parser.add_argument("--material", type=Path, default=ROOT / "material")
    parser.add_argument("--dest", type=Path, default=ROOT / "fit")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    train(args.material, args.material_seal, args.dest, args.workers, args.rounds)
