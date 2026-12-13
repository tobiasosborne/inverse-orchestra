"""Work-balanced conditional log likelihood and calibration on omitted compositions."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from . import Model, margins, reliability, winners


@dataclass(frozen=True)
class Example:
    work: int
    x: np.ndarray
    target: np.ndarray
    success: np.ndarray
    classes: np.ndarray


def fit(rows, penalty=20.0):
    """One unit of loss per work. Only the supplied rows enter fitting."""
    x = np.vstack([r.x for r in rows])
    lengths = [len(r.x) for r in rows]
    ix = np.repeat(np.arange(len(rows)), lengths)
    start = np.r_[0, np.cumsum(lengths)[:-1]]
    _, work, counts = np.unique([r.work for r in rows], return_inverse=True, return_counts=True)
    wt = 1.0 / counts[work]
    target = np.concatenate([softmax(30 * r.target) for r in rows])
    expected = (wt[ix] * target) @ x

    # Regularize toward twice the sum of the hand-designed scores.
    def objective(delta):
        beta = 2 + delta
        scores = x @ beta
        peak = np.maximum.reduceat(scores, start)
        num = np.exp(scores - peak[ix])
        den = np.add.reduceat(num, start)
        ll = wt @ (np.log(den) + peak) - expected @ beta
        grad = (num * (wt / den)[ix]) @ x - expected
        return ll + 0.5 * penalty * (delta @ delta), grad + penalty * delta

    solution = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    return 2 + solution.x


def calibrate(rows, weights):
    """Fit monotone rank and margin effects on inner out-of-work predictions."""
    design, labels, scale = [], [], []
    for r in rows:
        scores = r.x @ weights[r.work]
        order = winners(scores, r.classes, 5)
        for j, (i, gap) in enumerate(zip(order, margins(scores, order), strict=True)):
            design.append(reliability(gap, j))
            labels.append(r.success[i])
            scale.append(1 / sum(row.work == r.work for row in rows))
    x, y, w = map(np.asarray, (design, labels, scale))

    def likelihood(b):
        logits = x @ b
        loss = w @ (np.logaddexp(0, logits) - y * logits)
        return loss + 0.5 * (b @ b), (w * (expit(logits) - y)) @ x + b

    bounds = [(None, None), (0, None), (0, None)]
    solution = minimize(likelihood, np.zeros(3), method="L-BFGS-B", bounds=bounds, jac=True)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.x


def crossfit(features, rows):
    """Cache pair exclusions. The outer work enters neither fit nor calibration."""
    works = sorted({r.work for r in rows})
    if len(works) < 3:
        raise ValueError("Need at least three compositions")
    weights = {}
    for size in (0, 1, 2):
        for omitted in combinations(works, size):
            group = frozenset(omitted)
            weights[group] = fit([r for r in rows if r.work not in group])
    models = {}
    for omit in [*works, None]:
        other = [r for r in rows if r.work != omit]
        out = frozenset() if omit is None else frozenset([omit])
        inner = {r.work: weights[out | {r.work}] for r in other}
        models[omit] = Model(features, weights[out], calibrate(other, inner))
    return models
