"""Frozen synthetic checks for pulse count, physical downbeats and bar numbering."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.song_clock import analyze
from scripts.song_clock_synthetic import SCENARIOS, synth


def matches(first, second, tolerance=0.16):
    i = j = hit = 0
    while i < len(first) and j < len(second):
        if first[i] < second[j] - tolerance:
            i += 1
        elif first[i] > second[j] + tolerance:
            j += 1
        else:
            hit += 1
            i += 1
            j += 1
    return hit


def evaluate(clock, case):
    gold = case.clock
    beats = gold.times[:-1]
    quarter_error = abs(clock.position(beats) - gold.quarters[:-1])
    physical = (
        2 * matches(clock.downbeats, gold.downbeats) / (len(clock.downbeats) + len(gold.downbeats))
    )
    index_matches = sum(
        a == b and abs(u - v) <= 0.16
        for a, b, u, v in zip(
            clock.meters, gold.meters, clock.time(clock.bars[:-1]), gold.time(gold.bars[:-1])
        )
    )
    bar = 2 * index_matches / (len(clock.meters) + len(gold.meters))
    sung = None
    if len(case.sung):
        target, seconds = case.sung.T
        sung = float(np.mean(abs(clock.position(seconds) - target) <= 0.125))
    return {
        "pulse_position": float(np.mean(quarter_error <= 0.125)),
        "singing_position": sung,
        "downbeat": float(physical),
        "bar": float(bar),
        "bar_difference": len(clock.meters) - len(gold.meters),
    }


def run(pair):
    scenario, seed = pair
    case = synth(scenario, seed)
    readings, controls = analyze(case.d, case.attacks)
    chosen = readings[0]
    if scenario == "instrumental":
        controls["no_solo"] = chosen.clock
    else:
        controls["no_solo"] = analyze(case.d, case.attacks, use_solo=False)[0][0].clock
    pred = {"primary": chosen.clock, **controls}
    records = {name: evaluate(clock, case) for name, clock in pred.items()}
    for reading in readings:
        json.dumps(reading.as_dict(), allow_nan=False)
    return {
        "scenario": scenario,
        "seed": seed,
        "arms": records,
        "clock": chosen.clock.as_dict(),
        "alternatives": [evaluate(r.clock, case) for r in readings],
        "posterior": chosen.diagnostics["mean_bar_mass"],
        "agreement": chosen.diagnostics["elapsed_agreement"],
        "review": len(chosen.diagnostics["review_bars"]) / len(chosen.clock.meters),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/song-clock/simulation"))
    parser.add_argument("--start", type=int, default=20)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    pairs = [(name, k) for name in SCENARIOS for k in range(args.start, args.start + args.count)]
    root = args.out
    record = begin_run(
        Path.cwd(),
        root,
        inputs=[
            Path(__file__),
            "scripts/song_clock_synthetic.py",
            "experiments/conductor/clock.py",
            *Path("experiments/song_clock").glob("*.py"),
        ],
        outputs=[root / "scores.json"],
        settings={"inputs": pairs, "primary": "primary"},
    )
    print("Freeze", record.freeze_digest, flush=True)
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, row in enumerate(pool.map(run, pairs), 1):
            records.append(row)
            if i % args.count == 0:
                print(row["scenario"], i, flush=True)
    with (root / "scores.json").open("x") as f:
        json.dump(records, f, sort_keys=True, allow_nan=False)
    seal = record.seal()
    verify_run(Path.cwd(), root, seal)
    print("Seal", seal)


if __name__ == "__main__":
    main()
