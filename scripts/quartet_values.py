"""Fit conditional onset and release classifiers from the best supervised warps."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.quartet.rhythm import marked_grid, onset_examples, release_examples

from .quartet_data import CACHE
from .quartet_models import candidates, match
from .quartet_reference import development
from .quartet_train import read_features, records, targets


def examples(r):
    options, _, merit = candidates(r)
    if max(merit) < 0.62:
        return None
    d = read_features(r)
    path = options[merit.argmax()]
    notes = targets(development(r))[0]
    detected, labels = match(d, path, notes)
    idx = np.full(len(d["meta"]), -1)
    idx[detected] = labels
    x, i, j, grid = onset_examples(d, path)
    t = notes[idx[i], 0] * 24
    known = (idx[i] >= 0) & np.isin(t, grid)
    on = x[known], (t == grid[j])[known]
    label = notes[labels]
    start = label[:, 0] * 24
    end = label[:, 1] * 24
    stop = np.min(
        np.where(
            (label[:, 3:4] == label[:, 3]) & (start[None, :] > start[:, None]),
            start,
            path.length * 24,
        ),
        axis=1,
    )
    valid = np.isin(start, grid) & (stop >= end) & (end <= path.length * 24)
    if not valid.any():
        return None
    slots, _ = marked_grid(path, np.rint(start[valid]).astype(int))
    z, row, g = release_examples(d, path, detected[valid], start[valid], stop[valid], slots)
    y = end[valid][row] == g
    observed = np.isin(row, np.unique(row[y]))
    return on, (z[observed], y[observed])


def train(roles):
    with ProcessPoolExecutor(6) as pool:
        pairs = [v for v in pool.map(examples, records(roles)) if v]
    result = []
    for group in zip(*pairs, strict=True):
        x, y = [np.concatenate(v) for v in zip(*group, strict=True)]
        model = HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=18,
            min_samples_leaf=55,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=1059,
        )
        result.append(model.fit(x, y))
        print(x.shape, y.sum(), flush=True)
    return tuple(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    file = CACHE / ("values_all.joblib" if args.refit else "values.joblib")
    joblib.dump(train(["train", "dev"] if args.refit else ["train"]), file, compress=2)
