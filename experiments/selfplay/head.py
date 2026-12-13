"""Small multi-label sections head and time-preserving decoding controls."""

import numpy as np
from scipy.special import expit

from experiments.sections.detect import select
from orchestra.parts import NTRAIN, PARTS, PERC

from .acoustic import fixed_scores


def design(features, columns):
    return np.column_stack([features[k] for k in columns]).astype(np.float32)


def probability(x, state):
    x = ((x - state["mean"]) / state["scale"]).clip(-4, 4)
    output = []
    for a, b, c, d, e, f in zip(
        *(state[k] for k in ("w1", "b1", "w2", "b2", "w3", "b3")), strict=True
    ):
        z = x @ a + b
        h = (z * expit(z)) @ c + d
        output.append(expit((h * expit(h)) @ e + f))
    values = np.mean(output, axis=0)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite section probability")
    return values


def thresholded(e, scores, cut, drums):
    levels = np.broadcast_to(cut, (len(PARTS),)).copy()
    levels[PERC] = 1.0
    scores = scores.copy()
    scores[:, PERC] = 0.0
    rows = []
    for i, k in select(e.meta, scores, levels):
        rows.append([*e.meta[i, :3], k, i, scores[i, k]])
    return np.vstack([np.asarray(rows, float).reshape(-1, 6), drums])


def retune(e, cut, drums):
    limits = np.full(len(PARTS), cut, dtype=float)
    limits[NTRAIN:] = min(1.0, 0.36 * cut / 0.25)
    return thresholded(e, fixed_scores(e), limits, drums)


def relabel(e, original, scores):
    """Keep the original event inventory, including distinct unisons and drums."""
    changed = original.copy()
    for source in np.unique(original[:, 4]).astype(int):
        ix = np.flatnonzero((original[:, 4] == source) & (original[:, 3] != PERC))
        if not len(ix):
            continue
        pitch = e.meta[source, 2]
        order = np.argsort(-scores[source], kind="stable")
        usable = [k for k in order if k != PERC and PARTS[k].low <= pitch <= PARTS[k].high]
        if len(usable) < len(ix):
            raise ValueError("Outside the playable vocabulary")
        parts = usable[: len(ix)]
        changed[ix, 3] = parts
        changed[ix, 5] = scores[source, parts]
    return changed
