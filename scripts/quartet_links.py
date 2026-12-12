"""Train a pairwise continuation model from aligned development note events."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.quartet.links import pair_features

from .quartet_data import CACHE
from .quartet_models import candidates, match
from .quartet_reference import development
from .quartet_train import read_features, records, targets


def links(r):
    options, _, merit = candidates(r)
    if max(merit) < 0.62:
        return None
    d = read_features(r)
    path = options[merit.argmax()]
    notes = targets(development(r))[0]
    detected, labels = match(d, path, notes)
    staff = np.full(len(d["meta"]), -1)
    staff[detected] = notes[labels, 3]
    previous = np.full(len(staff), -1)
    for k in range(4):
        line = np.flatnonzero(staff == k)
        previous[line[1:]] = line[:-1]
    x, src, dest = pair_features(d)
    mask = (staff[src] >= 0) & (staff[dest] >= 0)
    return x[mask], (src == previous[dest])[mask]


def train(roles):
    with ProcessPoolExecutor(6) as pool:
        pairs = [v for v in pool.map(links, records(roles)) if v]
    x, y = [np.concatenate(v) for v in zip(*pairs, strict=True)]
    print(x.shape, y.sum(), flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=115,
        max_leaf_nodes=19,
        min_samples_leaf=55,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=1059,
    )
    return model.fit(x, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    file = CACHE / ("links_all.joblib" if args.refit else "links.joblib")
    joblib.dump(train(["train", "dev"] if args.refit else ["train"]), file, compress=2)
