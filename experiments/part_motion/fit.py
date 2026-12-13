"""Fit small shared coefficients from training-only performance labels."""

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit

from orchestra.parts import NTRAIN

from .links import GROUPS, features, odds
from .predict import VERSION, Model

RIDGE = 150.0


def targets(track, ref):
    """Maximize allowed hits per section and pitch, then prefer near, clear attacks."""
    out = np.zeros_like(track.scores, dtype=float)
    allowed = track.allowed
    for k in range(NTRAIN):
        section = ref[ref[:, 3] == k]
        for pitch in np.unique(section[:, 2]):
            t = section[section[:, 2] == pitch, 0]
            ids = np.flatnonzero((track.notes[:, 2] == pitch) & allowed[:, k])
            if not len(ids):
                continue
            delta = abs(t[:, None] - track.notes[ids, 0])
            cost = (delta / 0.1) ** 2 + 0.05 * (1 - track.support[ids])
            penalty = 2 * (len(t) + 1)
            cost[delta > 0.10000001] = 2 * penalty
            _, positions = linear_sum_assignment(
                np.column_stack([cost, np.full((len(t), len(t)), penalty)])
            )
            out[ids[positions[positions < len(ids)]], k] = 1.0
    return out


def fit(rows):
    x, y, base = [], [], []
    for track, ref in rows:
        mask = track.allowed
        f = features(track)
        x.append(np.column_stack([f[c][mask] for c in GROUPS["both"]]))
        y.append(targets(track, ref)[mask])
        base.append(odds(track.scores[mask]))
    all_x = np.concatenate(x)
    y = np.concatenate(y)
    base = np.concatenate(base)
    if not 0 < y.sum() < len(y):
        raise ValueError("Need positive and negative training assignments")
    models = {}
    for name, columns in GROUPS.items():
        subset = all_x[:, [GROUPS["both"].index(c) for c in columns]]
        centre = subset.mean(axis=0)
        centre[0] = 0
        scale = np.maximum(0.06, subset.std(axis=0))
        scale[0] = 1
        z = np.ascontiguousarray(((subset - centre) / scale).clip(-5, 5))

        def objective(w, z=z):
            logit = base + z @ w
            loss = (np.logaddexp(logit, 0) - logit * y).sum() + 0.5 * RIDGE * (w @ w)
            return loss, z.T @ (expit(logit) - y) + RIDGE * w

        result = minimize(
            objective,
            np.zeros(len(columns)),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500, "ftol": 1e-11},
        )
        if not result.success:
            raise RuntimeError(result.message)
        trained = Model(
            name, columns, tuple(centre.tolist()), tuple(scale.tolist()), tuple(result.x.tolist())
        )
        models[name] = trained.record()
    return {
        "version": VERSION,
        "models": models,
        "samples": len(y),
        "positives": int(y.sum()),
        "ridge": RIDGE,
    }
