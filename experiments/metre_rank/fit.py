"""Work-balanced conditional log likelihood and calibration on omitted compositions."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import Model, winners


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
    """Report observed success per rank and a descriptive Wilson interval.

    Different performances of a work contribute one averaged observation.
    Margins alone gave an overconfident prediction in the pilot.
    """
    by_work = {}
    for r in rows:
        scores = r.x @ weights[r.work]
        order = winners(scores, r.classes, 5)
        by_work.setdefault(r.work, []).append(r.success[order])
    values = np.stack([np.mean(examples, axis=0) for examples in by_work.values()])
    # One effective observation per composition, even with multiple takes.
    # Retain nonzero width if no calibration item succeeds at a lower rank.
    n, p, z = len(values), values.mean(axis=0), 1.96
    center = (n * p + 0.5 * z * z) / (n + z * z)
    half = z * np.sqrt(n * p * (1 - p) + 0.25 * z * z) / (n + z * z)
    return np.column_stack((p, np.minimum(p, center - half), np.maximum(p, center + half))).clip(
        0, 1
    )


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
