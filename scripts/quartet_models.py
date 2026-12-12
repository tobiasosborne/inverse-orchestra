"""Fit the path ranker and voice model from the declared training works."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesClassifier

from experiments.quartet import clock
from experiments.quartet.events import staff_features
from experiments.quartet.models import Decoder, fit_ranker

from .quartet_data import CACHE, digest
from .quartet_reference import development
from .quartet_train import build, read_features, records, targets


def candidates(rec):
    with np.load(CACHE / "paths" / (rec["sha256"] + ".npz")) as f:
        d = dict(f)
    options = [clock.Path((int(m), int(u)), int(r), d[f"n{n}"]) for m, u, r, n in d["grid"]]
    return options, d["x"], d["y"]


def match(d, path, truth):
    # Used only for supervised assignment labels. Bipartite matching keeps
    # a single detection from receiving both labels of a violin unison.
    raw = d["meta"][clock.attacks(d)]
    x = path.position(raw[:, 0])
    y = path.position(raw[:, 1])
    onset = abs(x[:, None] - truth[:, 0])
    err = onset + 0.10 * np.minimum(1, abs(y[:, None] - truth[:, 1]))
    err[(onset > 0.24) | (raw[:, 2, None] != truth[:, 2])] = 100
    i, j = linear_sum_assignment(err)
    mask = err[i, j] < 0.28
    return i[mask], j[mask]


def train(roles):
    build(roles)
    scores = []
    players = []
    for rec in records(roles):
        options, x, y = candidates(rec)
        if max(y) < 0.62:
            continue
        scores.append((x, y))
        path = options[y.argmax()]
        d = read_features(rec)
        truth = targets(development(rec))[0]
        i, j = match(d, path, truth)
        players.append((staff_features(d)[i], truth[j, 3]))
    X, Y = [np.concatenate(group) for group in zip(*scores, strict=True)]
    A, B = [np.concatenate(group) for group in zip(*players, strict=True)]
    print(len(scores), "clips", len(X), "clocks", len(A), "matched notes", flush=True)
    staff = ExtraTreesClassifier(
        n_estimators=110, min_samples_leaf=4, max_depth=20, n_jobs=6, random_state=149
    )
    staff.fit(A, B)
    staff.n_jobs = 1
    return Decoder(fit_ranker(X, Y), staff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    file = Path(CACHE / ("refit.joblib" if args.refit else "initial.joblib"))
    model = train(["train", "dev"] if args.refit else ["train"])
    joblib.dump(model, file, compress=2)
    print("Model SHA-256", digest(file))
