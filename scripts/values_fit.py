"""Fit an interpretable conditional logit on the ten training passages only."""

import argparse
import resource
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.provenance import file_manifest, file_sha256
from experiments.values.choices import options
from experiments.values.pulse import subdivision
from orchestra.corpus import ANNOTATIONS
from symphony.score import Score

from .duet_data import dump
from .values_labels import ROOT, measure_labels, pairs, panel


def training_rows(score, path):
    refs, lengths, scale = measure_labels(path, score)
    obs, truth = pairs(score, refs)
    labels = np.zeros(len(score.notes))
    # Non-dyadic re-scaling can turn a straight beat into a false triplet label.
    if np.log2(scale).is_integer():
        labels[obs] = lengths[truth] * scale
    starts, unit = subdivision(score)
    choices = options(score, starts, unit)
    ok = choices.ticks == labels[choices.rows]
    selected = np.logical_or.reduceat(ok, choices.first)[choices.rows]
    return (
        choices.names,
        choices.features[selected],
        ok[selected],
        (np.diff(choices.rows, prepend=-1) != 0)[selected],
        len(obs),
    )


def fit(rows, penalty=5.0, omit=()):
    """Each matched attack competes only against its own legal alternatives."""
    names = rows[0][0]
    if any(row[0] != names for row in rows):
        raise ValueError("Different value features")
    x, y, start = (np.concatenate([r[j] for r in rows]) for j in (1, 2, 3))
    x = x[:, [name not in omit for name in names]]
    names = [name for name in names if name not in omit]
    first = np.flatnonzero(start)
    ids = np.cumsum(start) - 1
    if not len(first) or not np.all(np.add.reduceat(y, first) == 1):
        raise ValueError("Expected one target per note")

    def objective(w):
        scores = x @ w
        z = np.exp(scores - np.maximum.reduceat(scores, first)[ids])
        p = z / np.add.reduceat(z, first)[ids]
        value = -np.log(p[y]).sum() + penalty * (w @ w) / 2
        return value, (p - y) @ x + penalty * w

    result = minimize(objective, np.zeros(len(names)), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError(result.message)
    return dict(zip(names, result.x, strict=True))


def train(dest):
    if dest.exists():
        raise FileExistsError(dest)
    start = time.monotonic()
    inputs = [
        Path(__file__),
        Path("scripts/values_labels.py"),
        Path("orchestra/corpus.py"),
        Path("symphony/score.py"),
        *Path("experiments/values").glob("*.py"),
    ]
    dataset = panel(range(1, 11))
    rows = []
    for path, key in dataset:
        source = ROOT / "predictions" / key / "joint" / "ledger.json"
        inputs.extend((source, ANNOTATIONS / (path.stem + ".csv")))
        rows.append(training_rows(Score.load(source), path))
    omitted = {"recurrent", "other_ends", "fraction", "other_starts", "prior_starts", "echo"}
    weights = {"full": fit(rows), "without_peers": fit(rows, omit=omitted)}
    dest.mkdir(parents=True, exist_ok=False)
    model = dest / "model.json"
    dump(model, weights)
    dump(
        dest / "training.json",
        {
            "model": file_sha256(model),
            "matched": sum(r[4] for r in rows),
            "trained": sum(int(r[2].sum()) for r in rows),
            "inputs": file_manifest(Path.cwd(), inputs),
        },
    )
    print(
        "Model",
        file_sha256(model),
        "seconds",
        time.monotonic() - start,
        "peak KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    train(p.parse_args().out)
