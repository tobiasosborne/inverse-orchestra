"""Development only. Change how frozen timbres are compared after the first transfer test."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from experiments.library import Library
from experiments.library.features import INSTRUMENTS
from experiments.library.material import ROOT, tinysol, write
from scripts.library_grade import errors, measure_single, natural_files, verify


def decisions(grid, ranges, pitch, observed):
    """Compare every candidate using the same pitch and no observed dynamic.

    Grid axes are instrument, concert pitch, five dynamic levels, phase and partial.
    The input observed is note by phase by partial. Use sustain only.
    """
    estimates = []
    for voice in grid:
        candidate = voice[pitch].transpose(1, 0, 2, 3)
        estimates.append(errors(pitch, observed, candidate))
    scores = np.stack(estimates)
    # Express both costs on comparable scales using the first transfer results.
    # These choices are development, never used in the original grader.
    db = scores[..., 1] / 1.2
    linear = scores[..., 3] / 0.04
    low, high = ranges.T
    outside = np.maximum(0, np.maximum(low[:, None] - pitch, pitch - high[:, None]))
    penalty = (outside / 4.0) ** 2
    decisions = {}
    for metric, cost in {"linear": linear, "db": db, "mixed": 0.5 * (db + linear)}.items():
        # A marginal cost gives some credit for matching at more than one level.
        marginal = np.log(cost.shape[1]) - logsumexp(-cost, axis=1)
        for kind, loss in (("fixed", cost[:, 2]), ("marginal", marginal)):
            decisions[f"{kind}_{metric}"] = loss.argmin(axis=0)
            decisions[f"{kind}_{metric}_range"] = (loss + penalty).argmin(axis=0)
    return decisions


def identify(truth, predicted):
    confusion = np.zeros((len(INSTRUMENTS), len(INSTRUMENTS)), int)
    np.add.at(confusion, (truth, predicted), 1)
    accuracy = confusion.diagonal() / confusion.sum(axis=1)
    return {
        "macro": float(accuracy.mean()),
        "accuracy": accuracy.tolist(),
        "confusion": confusion.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 11))
    parser.add_argument("--run", type=Path, default=ROOT)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/library/identity-development.json")
    )
    args = parser.parse_args()
    receipt = verify(args.run)
    metadata = Library(args.run / "bank.npz").metadata()["sources"]
    ranges = np.array([metadata[name]["range"] for name in INSTRUMENTS])
    predictions = []
    for name in INSTRUMENTS:
        stem = name.lower().replace(" ", "_")
        with np.load(args.run / "prediction" / (stem + "_predictions.npz")) as archive:
            predictions.append(archive["transfer"])
    grid = np.stack(predictions)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(measure_single, natural_files(tinysol()), chunksize=8))
    labels, obs = zip(*rows, strict=True)
    truth, _, pitch, _ = np.array(labels).T
    output = {
        "development": True,
        "sha256": receipt["sha256"],
        "order": INSTRUMENTS,
        "n": len(rows),
        "results": {},
    }
    for arm, variant in enumerate(receipt["variants"]):
        answers = decisions(grid[:, arm], ranges, pitch, np.array(obs))
        result = {key: identify(truth, pred) for key, pred in answers.items()}
        output["results"][variant] = result
        print(variant, {k: round(v["macro"], 4) for k, v in result.items()}, flush=True)
    write(args.output, output)


if __name__ == "__main__":
    main()
