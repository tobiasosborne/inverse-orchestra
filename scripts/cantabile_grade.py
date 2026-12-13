"""Release unseen VocalSet singers after sealing the grid, then compare fixed responses."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.cantabile.assess import METHODS, PITCHES, gestures, panels, score
from experiments.cantabile.source import HOME, acquire
from experiments.cantabile.voice import ROLES, VOWELS
from experiments.provenance import file_sha256, verify_run
from scripts.cantabile_fit import TRAIN, TRAIN_SEAL, observations
from scripts.cantabile_predict import RUN


def grade(args):
    verify_run(Path.cwd(), args.run, args.prediction_seal)
    verify_run(Path.cwd(), TRAIN, TRAIN_SEAL)
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.source_seal:
        verify_run(Path.cwd(), args.source, args.source_seal)
        expected = json.loads((args.source / "freeze.json").read_text())["settings"]["prediction"]
        if args.prediction_seal != expected:
            raise ValueError("Different prediction at release")
        seal = args.source_seal
    else:
        seal = acquire(args.source, True, prediction=args.prediction_seal)
    rows = json.loads((args.source / "index.json").read_text())
    seen = {r["sha256"] for r in json.loads((TRAIN / "index.json").read_text())}
    overlap = [r["entry"] for r in rows if r["sha256"] in seen]
    with np.load(args.run / "grid.npz", allow_pickle=False) as archive:
        grid = archive["profiles"]

    def query(role, key, vowel, dynamic):
        return grid[ROLES.index(role), PITCHES.index(key), VOWELS.index(vowel), dynamic]

    with ProcessPoolExecutor(args.workers) as pool:
        data = pool.map(observations, [(args.source, r) for r in rows], chunksize=2)
        results = [score(row, obs, query) for row, obs in data]
    primary = [r for r in results if r["style"] in ("forte", "pp")]
    straight = [r for r in results if r["exercise"] == "long_tones" and r["style"] == "straight"]
    identify = {key: sum(r["nearest"].get(key) == r["vowel"] for r in primary) for key in METHODS}
    summary = panels(results)
    output = {
        "prediction": args.prediction_seal,
        "source": seal,
        "overlap": overlap,
        "summary": summary,
        "primary_vowels": identify,
        "motion": gestures(primary),
        "straight_motion": gestures(straight),
        "records": results,
    }
    verify_run(Path.cwd(), args.source, seal)
    verify_run(Path.cwd(), args.run, args.prediction_seal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(output, f, indent=2, sort_keys=True, allow_nan=False)
    for label, info in summary.items():
        print(label, info["n"], {k: round(x, 3) for k, x in info["mean"].items()})
    print("Cross-split exact duplicates", overlap, "vowel correct", identify)
    print("Grade", file_sha256(args.out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, default=HOME / "held")
    parser.add_argument("--source-seal")
    parser.add_argument("--out", type=Path, default=Path("outputs/cantabile/grade.json"))
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    grade(parser.parse_args())
