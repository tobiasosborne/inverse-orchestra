"""Fit equal-size timbre classifiers from two renders of the same chamber exercises."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.portfolio.classifier import METHODS, features
from experiments.portfolio.exercises import SECTIONS
from experiments.provenance import begin_run, verify_run

from .portfolio_listen import DEST, PASSES

FIT = Path("runs/portfolio/models")


def align(data):
    _, a, b = np.intersect1d(
        data["recorded_ref"], data["synthetic_ref"], assume_unique=True, return_indices=True
    )
    label = data["recorded_target"][a]
    if not np.array_equal(label, data["synthetic_target"][b]):
        raise ValueError("The matched events disagree on instrument")
    x = np.stack(
        [
            features(
                data[arm + "_meta"][ix, 2],
                data[arm + "_prob"][ix],
                data[arm + "_emb"][ix],
                data[arm + "_hidden"][ix],
            )
            for arm, ix in zip(PASSES, (a, b), strict=True)
        ]
    )
    return x, label


def fit(x, y):
    if set(y) != set(SECTIONS):
        raise ValueError("Missing or unexpected instrument")
    # Keep rare and common instruments on equal footing in this test of colour.
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(0.05)
    model = LogisticRegression(alpha=48.0, class_weight="balanced", max_iter=2400, tol=1.0e-6)
    model.fit((x - mean) / scale, y)
    if not np.array_equal(model.classes_, SECTIONS):
        raise ValueError("Instrument order changed")
    beta = model.coef_ / scale
    return np.column_stack([model.intercept_ - beta @ mean, beta])


def run(root, seal, dest):
    evidence = verify_run(Path.cwd(), root, seal)
    output = dest / "linear.npz"
    receipt = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *evidence,
            root / "freeze.json",
            root / "seal.json",
            Path(__file__),
            "experiments/portfolio/classifier.py",
            "experiments/portfolio/exercises.py",
        ],
        outputs=[output],
        settings={
            "evidence": seal,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    training = []
    for f in sorted(evidence):
        with np.load(f, allow_pickle=False) as data:
            training.append(align(data))
    x = np.concatenate([a for a, _ in training], axis=1)
    y = np.concatenate([b for _, b in training])
    choice = np.random.default_rng(42).integers(0, 2, size=len(y))
    # Exactly one example per heard score event for every method.
    mixed = x[choice, np.arange(len(y))]
    weights = {name: fit(values, y) for name, values in zip(METHODS, (*x, mixed), strict=True)}
    with output.open("xb") as f:
        np.savez(f, **weights)
    signature = receipt.seal()
    verify_run(Path.cwd(), dest, signature)
    print(
        "Examples per arm",
        len(y),
        "parameters per classifier",
        weights["recorded"].size,
        flush=True,
    )
    print(
        "Class counts",
        dict(zip(map(int, SECTIONS), map(int, np.unique(y, return_counts=True)[1]), strict=True)),
    )
    print("Model seal", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=FIT)
    args = p.parse_args()
    run(args.root, args.seal, args.out)
