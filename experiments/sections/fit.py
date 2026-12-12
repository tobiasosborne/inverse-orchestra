"""Small discriminative listeners trained on pooled channel and speed evidence."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from orchestra.parts import NTRAIN


def labels(meta, reference):
    """One vote per performed pitch. Keep simultaneous chairs on a shared attack."""
    visits = np.zeros((len(meta), NTRAIN), np.int16)
    for start, _, pitch, section in reference:
        available = (abs(meta[:, 0] - start) <= 0.10000001) & (meta[:, 2] == pitch)
        if available.any():
            cost = abs(meta[:, 0] - start) - 0.028 * meta[:, 4]
            i = np.argmin(np.where(available, cost, np.inf))
            visits[i, int(section)] += 1
    return visits


def train(samples, workers=4):
    x = np.concatenate([a for a, _ in samples])
    votes = np.concatenate([b for _, b in samples])
    if x.ndim != 3 or x.shape[:2] != votes.shape or not np.isfinite(x).all():
        raise ValueError("Invalid training examples")
    x = x.reshape(-1, x.shape[2])
    votes = votes.ravel()
    if not np.any(votes > 1):
        raise ValueError("No unison examples")
    shared = {
        "max_leaf_nodes": 15,
        "max_iter": 150,
        "min_samples_leaf": 65,
        "l2_regularization": 3,
        "random_state": 0,
        "early_stopping": False,
    }
    forest = ExtraTreesClassifier(
        n_estimators=80, min_samples_leaf=7, max_depth=24, random_state=123, n_jobs=workers
    )
    positive = votes > 0
    forest.fit(x, positive)
    forest.n_jobs = 1
    return {
        "boost": HistGradientBoostingClassifier(**shared).fit(x, positive),
        "forest": forest,
        "together": HistGradientBoostingClassifier(
            **{**shared, "max_iter": 90, "max_leaf_nodes": 8}
        ).fit(x, votes >= 2),
    }
