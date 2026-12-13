"""The label is local proximity to another attack absent from the base reading."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .observe import FPS, WIDTHS


def labels(grid, rows, reference):
    output = np.zeros(len(grid), bool)
    parents, frames = grid.T
    for p, k in np.unique(rows[:, 2:4], axis=0):
        active = (rows[:, 2] == p) & (rows[:, 3] == k)
        times = reference[(reference[:, 2] == p) & (reference[:, 3] == k), 0]
        if not len(times):
            continue
        observed = rows[active, 0]
        missed = times[np.all(abs(observed[:, None] - times) > 0.10000001, axis=0)]
        ids = np.flatnonzero(active[parents])
        output[ids] = np.any(abs(frames[ids, None] / FPS - missed) <= 0.04000001, axis=1)
    return output


def fit(x, y):
    if x.ndim != 2 or x.shape != (len(y), WIDTHS["full"]) or not 0 < y.sum() < len(y):
        raise ValueError("Expected complete training rows")
    return {
        method: HistGradientBoostingClassifier(
            learning_rate=0.075,
            max_iter=85,
            max_leaf_nodes=12,
            min_samples_leaf=65,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=5241,
        ).fit(x[:, :width], y)
        for method, width in WIDTHS.items()
    }


def pack(classifier, x):
    """Export plain numeric splits. Check equivalence on a fixed slice of real rows."""
    from .read import posterior

    trees = []
    for (predictor,) in classifier._predictors:
        nodes = predictor.nodes
        if nodes["is_categorical"].any():
            raise ValueError("Only numeric trees can be exported")
        trees.append(
            np.column_stack(
                [nodes[k] for k in ("feature_idx", "num_threshold", "left", "right", "value")]
            ).tolist()
        )
    result = {"trees": trees, "bias": float(classifier._baseline_prediction.item())}
    check = x[:: max(1, len(x) // 2048)]
    if not np.allclose(
        posterior(result, check), classifier.predict_proba(check)[:, 1], atol=1.0e-10, rtol=0
    ):
        raise ValueError("Export changed the model")
    return result
