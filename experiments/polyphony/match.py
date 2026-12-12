"""Training and evaluation alignment. Never imported by the detector."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from orchestra.parts import NTRAIN

TOLERANCE = 0.10000001


def labels(meta, reference, *, strength=None, desks=None):
    """Match distinct performed onsets one-to-one within each concert pitch.

    A time tolerance defines eligible pairs. Only exact synchronous attacks in
    the annotation can label multiple players on one proposal. When the source
    gives staff names, exclude duplicate annotations of one player's event.
    """
    votes = np.zeros((len(meta), NTRAIN), np.int16)
    if strength is None:
        strength = meta[:, 4] if meta.shape[1] > 4 else np.ones(len(meta))
    strength = np.clip(strength, 0, 1)
    for pitch in np.intersect1d(meta[:, 2], reference[:, 2]):
        ids = np.flatnonzero(meta[:, 2] == pitch)
        ref = np.flatnonzero(reference[:, 2] == pitch)
        starts, index = np.unique(reference[ref, 0], return_inverse=True)
        delta = abs(starts[:, None] - meta[ids, 0])
        # Include a dummy assignment for every unmatched onset. We prefer a
        # nearby strong attack, while distinct attacks must never share it.
        cost = (delta / 0.10) ** 2 + 0.45 * (1 - strength[ids])
        cost[delta > TOLERANCE] = 4
        pairs = np.column_stack([cost, np.full((len(starts), len(starts)), 1.6)])
        rows, cols = linear_sum_assignment(pairs)
        for r, c in zip(rows, cols, strict=True):
            if c >= len(ids):
                continue
            seen = set()
            for j in ref[index == r]:
                k = int(reference[j, 3])
                chair = (k, j if desks is None else desks[j])
                if chair not in seen:
                    votes[ids[c], k] += 1
                    seen.add(chair)
    return votes


def targets(meta, reference):
    votes = labels(meta, reference)
    return np.column_stack([votes.any(axis=1), votes > 0]).astype(np.float32)
