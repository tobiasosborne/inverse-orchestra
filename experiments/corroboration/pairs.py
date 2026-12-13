"""Correspondence between detected pitches after score-free time alignment."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.bridge.sync import Match
from experiments.sections.detect import Evidence


@dataclass(frozen=True)
class Partner:
    key: str
    other: Evidence
    timing: Match


def exclusive(x, y, radius=0.16):
    """Minimum squared lag among maximum-cardinality pairs, within one pitch.

    A pair costs at most one unit. Sending an attack to a spare column
    costs more than *all* possible pairs. Partition at gaps on either side
    to avoid a whole-movement assignment for a recurring key.
    """
    if not (0 < radius < np.inf) or x.ndim != 1 or y.ndim != 1:
        raise ValueError("Expected finite positive tolerance and two time vectors")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite onset")
    if not len(x) or not len(y):
        return
    times = np.r_[x, y]
    order = np.argsort(times, kind="stable")
    for group in np.split(order, 1 + np.flatnonzero(np.diff(times[order]) > radius)):
        a, b = group[group < len(x)], group[group >= len(x)] - len(x)
        if not len(a) or not len(b):
            continue
        if len(a) == len(b) == 1:
            yield int(a[0]), int(b[0])
            continue
        delta = abs(x[a, None] - y[b])
        cost = np.where(delta <= radius, (delta / radius) ** 2, np.inf)
        spare = np.full((len(a), len(a)), float(min(len(a), len(b)) + 1))
        rows, cols = linear_sum_assignment(np.column_stack([cost, spare]))
        for i, j in zip(rows, cols, strict=True):
            if j < len(b):
                yield int(a[i]), int(b[j])


def link(local, partner, *, displacement=0.0, gate=True):
    """Each peer can support at most one local attack per peer attack."""
    w, other = partner.timing, partner.other
    n = len(local.meta)
    empty = np.full(n, -1, dtype=int)
    if not w.accepted:
        return empty, np.zeros(n), np.zeros(n)
    t, trust = w.coordinates(local.meta[:, 0])
    if not gate:
        trust = ((local.meta[:, 0] >= w.left[0]) & (local.meta[:, 0] <= w.left[-1])).astype(float)
    if not np.isfinite(displacement):
        raise ValueError("Expected a finite displacement")
    if displacement:
        t = (t + displacement - w.right[0]) % (w.right[-1] - w.right[0]) + w.right[0]
    target = empty
    lag = np.zeros(n)
    pitch = other.meta[:, 2] + w.transpose_right
    for p in np.intersect1d(local.meta[:, 2], pitch):
        a = np.flatnonzero((local.meta[:, 2] == p) & (trust > 0))
        b = np.flatnonzero(pitch == p)
        for i, j in exclusive(t[a], other.meta[b, 0]):
            target[a[i]] = b[j]
            lag[a[i]] = abs(t[a[i]] - other.meta[b[j], 0])
    return target, lag, trust
