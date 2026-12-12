"""Estimate attack bias and the acoustic hold separately from the section decision."""

import numpy as np
from scipy.spatial import cKDTree

from .trees import eligible


def features(o):
    """Candidate-level attack evidence and conditional release evidence per section."""
    start, end, p = o.meta[:, :3].T
    hold = end - start
    _, indices = cKDTree(start[:, None]).query(end[:, None], k=min(len(start), 32))
    j = indices.reshape(len(start), -1)
    gap = start[j] - end[:, None]
    dp = abs(p[j] - p[:, None])
    follows = start[j] > (start[:, None] + 0.045)
    same = np.exp(-np.abs(gap) / 0.16 - dp / 7) * o.support[j] * follows
    future = same[:, :, None] * o.prior[j, :12]
    weighted = future.sum(axis=1)
    stress = (gap[:, :, None] * future).sum(axis=1) / (weighted + 0.04)
    e = np.where(follows, np.abs(gap), 10.0)
    # Synchronous attack and release votes from different observed pitches.
    time = cKDTree(start[:, None])
    _, group = time.query(start[:, None], k=min(len(start), 24))
    group = group.reshape(len(start), -1)
    dt = start[group] - start[:, None]
    weight = np.exp(-0.5 * (dt / 0.045) ** 2) * o.support[group] * (p[:, None] != p[group])
    n = weight.sum(axis=1)
    cohort = (weight * dt).sum(axis=1) / (n + 0.1)
    peer = np.log(hold[group] / hold[:, None])
    onset = np.column_stack(
        [
            o.local,
            o.body[:, :28],
            o.body[:, 108:],
            p,
            np.log(hold),
            n,
            cohort,
            (weight * peer).sum(axis=1) / (n + 0.1),
            np.min(e, axis=1),
            same.sum(axis=1),
        ]
    )
    i, k = np.nonzero(eligible(o.meta))
    release = np.column_stack(
        [
            onset[i],
            o.base[i, k, :24],
            o.motion[i, k],
            weighted[i, k],
            stress[i, k],
            future.max(axis=1)[i, k],
            k,
        ]
    )
    return onset.astype(np.float32), release.astype(np.float32)


def predict(o, model):
    """Return one start time per proposal and a grid of section-specific releases."""
    onset, release = features(o)
    shift = np.clip(model["start"].predict(onset), -0.045, 0.045)
    start = np.maximum(0, o.meta[:, 0] + shift)
    correction = np.zeros((len(o.meta), 12))
    if len(release):
        correction[eligible(o.meta)] = model["hold"].predict(release)
    span = (o.meta[:, 1] - o.meta[:, 0])[:, None]
    end = start[:, None] + np.maximum(0.025, span * np.exp(correction.clip(-1.3, 1.3)))
    return start, end
