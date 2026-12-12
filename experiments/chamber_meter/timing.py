"""Refine subframe timing while preserving the selected written bar grid."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve


def _centers(onsets):
    groups = [0]
    for i, t in enumerate(onsets):
        if t - onsets[groups[-1]] > 0.050:
            groups.append(i)
    groups.append(len(onsets))
    return np.array([np.median(onsets[i:j]) for i, j in pairwise(groups)])


def _anchors(clock, onsets):
    q = clock.position(onsets)
    # The anchor eligibility is deliberately coarser than the final
    # engraving vocabulary. Offbeats cannot invent new pulse counts.
    snap = np.rint(2 * (q - clock.pickup)) / 2 + clock.pickup
    delta = onsets - clock.time(snap)
    keep = (snap >= 0) & (snap <= clock.bars[-1]) & (abs(q - snap) < 0.095) & (abs(delta) < 0.075)
    return snap[keep], delta[keep]


def refine_timing(clock, notes):
    """Use nearby onset groups to move tempo knots by at most 45 ms."""
    if len(clock.quarters) < 8:
        return None
    centers = _centers(notes[:, 0])
    at, errors = _anchors(clock, centers)
    if len(at) < max(12, 0.38 * len(centers)):
        return None
    knots = clock.quarters
    right = np.searchsorted(knots, at, side="right").clip(1, len(knots) - 1)
    left = right - 1
    fraction = (at - knots[left]) / (knots[right] - knots[left])
    obs = np.arange(len(at))
    design = coo_matrix(
        (np.r_[1 - fraction, fraction], (np.r_[obs, obs], np.r_[left, right])),
        shape=(len(at), len(knots)),
    ).tocsr()
    second = diags([1, -2, 1], [0, 1, 2], shape=(len(knots) - 2, len(knots)), dtype=float)
    regularizer = 0.83 * eye(len(knots), format="csr") + 2.4 * (second.T @ second)
    # One reweighted fit reduces the influence of expressive anticipations.
    weights = np.minimum(1.0, 0.042 / np.maximum(abs(errors), 1e-8))
    strength = design.multiply(weights[:, None])
    shift = spsolve((design.T @ strength + regularizer).tocsc(), strength.T @ errors)
    gaps = np.diff(clock.times)
    limit = np.minimum(0.045, 0.20 * np.minimum(np.r_[gaps[0], gaps], np.r_[gaps, gaps[-1]]))
    shift = shift.clip(-limit, limit)
    before = np.mean(abs(errors))
    after = np.mean(abs(errors - design @ shift))
    if before - after < 0.0025:
        return None
    return replace(
        clock,
        times=clock.times + shift,
        score=clock.score + 0.05,
        source=clock.source + "/onset-refined",
    )
