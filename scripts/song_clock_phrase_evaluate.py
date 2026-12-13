"""Measure absolute count and bar errors on generated single-take performances."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.song_clock.evidence import cues
from experiments.song_clock.phrases import (
    WEIGHT,
    anchors,
    assemble,
    correspondences,
    decode,
    interpret,
    proposals,
    solve,
)
from scripts.song_clock_evaluate import evaluate
from scripts.song_clock_phrase_synthetic import RETURNS, performance
from scripts.song_clock_synthetic import SCENARIOS


def _control(e, a, *, screen=True, nearby=True):
    pairs = correspondences(e, a, screen=screen)
    options = proposals(e, a, nearby=nearby)
    path = solve(options, pairs, WEIGHT)
    frames, n = assemble(options, path)
    return interpret(e, frames, n, pairs)[0]


def run(pair):
    scenario, seed = pair
    case = performance(scenario, seed)
    e = cues(case.d, case.attacks)
    a = anchors(e)
    choice, controls = decode(e, a)
    diagnostics = choice.diagnostics
    controls["unscreened"] = _control(e, a, screen=False)
    controls["no_nearby"] = _control(e, a, nearby=False)
    clocks = {"clock": choice.clock, **controls}
    scores = {name: evaluate(clock, case) for name, clock in clocks.items()}
    # Score the model's interval review flags in physical pulses. The
    # published clock metrics above continue to require correct written scale.
    unit = case.clock.quarters[1] - case.clock.quarters[0]
    intervals = []
    for row in diagnostics["intervals"]:
        duration = np.diff(case.clock.position([row["start"], row["end"]]))[0] / unit
        intervals.append(
            {
                "review": row["review"],
                "margin": row["conditional_margin"],
                "error": float(row["count"] - duration),
                "delta": row["count"] - row["independent"],
                "rough_delta": row["count"] - row["rough"],
            }
        )
    json.dumps(choice.as_dict(), allow_nan=False)
    return {
        "scenario": scenario,
        "seed": seed,
        "arms": scores,
        "clock": choice.clock.as_dict(),
        "intervals": intervals,
        "solver": diagnostics["solver"],
        "relations": diagnostics["relations"],
        "rejected": len(diagnostics["rejected"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/song-clock/phrases/simulation"))
    parser.add_argument("--start", type=int, default=40)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--standard-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    names = SCENARIOS if args.standard_only else (*SCENARIOS, *RETURNS)
    pairs = [(name, k) for name in names for k in range(args.start, args.start + args.count)]
    root = args.out
    record = begin_run(
        Path.cwd(),
        root,
        inputs=[
            Path(__file__),
            "scripts/song_clock_phrase_synthetic.py",
            "scripts/song_clock_synthetic.py",
            "scripts/song_clock_evaluate.py",
            "experiments/conductor/clock.py",
            "experiments/conductor/__init__.py",
            *Path("experiments/song_clock").glob("*.py"),
            *Path("experiments/song_clock/phrases").glob("*.py"),
        ],
        outputs=[root / "scores.json"],
        settings={
            "pairs": pairs,
            "primary": "clock",
            "workers": args.workers,
            "numpy": version("numpy"),
            "scipy": version("scipy"),
        },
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
