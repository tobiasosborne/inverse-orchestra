"""One scoring rule for all legal pitch and section pairs."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from orchestra.parts import NTRAIN, PARTS

BOUNDS = np.array([(p.low, p.high) for p in PARTS[:NTRAIN]])
ARMS = ("stereo", "detector", "acoustic")


def eligible(meta):
    return (meta[:, 2, None] >= BOUNDS[:, 0]) & (meta[:, 2, None] <= BOUNDS[:, 1])


def design(o):
    i, k = np.nonzero(eligible(o.meta))
    inputs = np.column_stack([o.base[i, k], o.motion[i, k], o.local[i, :28]])
    physical = np.column_stack(
        [
            o.body[i, :28],
            o.body[i, 28:38],
            o.body[i, 48:58],
            o.body[i, 68:78],
            o.body[i, 108:],
            o.section[i, k],
        ]
    )
    return i, k, inputs.astype(np.float32), physical.astype(np.float32)


def fit(x, y):
    # The second chair is conditional on a correct label, which limits
    # contamination by the much larger number of negative section cells.
    params = {
        "max_iter": 160,
        "max_leaf_nodes": 15,
        "max_bins": 127,
        "min_samples_leaf": 72,
        "l2_regularization": 4,
        "random_state": 305,
        "early_stopping": False,
    }
    forest = ExtraTreesClassifier(
        n_estimators=96, min_samples_leaf=7, max_depth=24, random_state=306, n_jobs=2
    )
    hit = y > 0
    forest.fit(x, hit)
    forest.n_jobs = 1
    boost = HistGradientBoostingClassifier(**params).fit(x, hit)
    together = HistGradientBoostingClassifier(
        **{**params, "max_iter": 90, "max_leaf_nodes": 8}
    ).fit(x[hit], y[hit] > 1)
    return {"boost": boost, "forest": forest, "together": together}


def probabilities(o, model, *, physical=True):
    i, k, x, z = design(o)
    if physical:
        x = np.column_stack([x, z])
    out = np.zeros((len(o.meta), NTRAIN, 3), np.float32)
    if len(i):
        for j, key in enumerate(("boost", "forest", "together")):
            out[i, k, j] = model[key].predict_proba(x)[:, 1]
    return out
