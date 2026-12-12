"""Estimate which acoustic attacks belong to the same continuing instrumental line."""

import itertools
from functools import lru_cache

import numpy as np
from scipy.special import logit

from .events import extract


def pair_features(d):
    idx, a, b, p, prob = extract(d)
    elapsed = a[:, None] - a
    silent = a[:, None] - b
    dest, src = np.nonzero((elapsed > 0.035) & (silent < 1.6) & (silent > -0.65) & (elapsed < 4))
    gap = a[dest] - b[src]
    dt = a[dest] - a[src]
    pitch = p[dest] - p[src]
    length = b - a
    order = np.arange(len(a))
    between = (a[None, :] > a[src, None] + 0.045) & (a[None, :] < a[dest, None] - 0.045)
    columns = [
        gap,
        abs(gap),
        dt,
        pitch,
        abs(pitch),
        p[dest],
        p[src],
        pitch % 12,
        between.sum(axis=1),
        length[src],
        length[dest],
        length[src] / dt,
        length[dest] / dt,
        np.abs(np.log(length[dest] / length[src])),
        gap / dt,
    ]
    for j in (src, dest):
        close = abs(a[None, :] - a[j, None]) < 0.055
        vertical = p[None, :] - p[j, None]
        columns.extend(
            [
                np.sum(close & (vertical > 0), axis=1),
                np.sum(close & (vertical < 0), axis=1),
                (close).sum(axis=1),
                prob[idx[j]],
                d["repair"][idx[j]],
            ]
        )
        for distance in (0, 3, 7):
            columns.append((between & (abs(vertical) <= distance)).sum(axis=1))
    # Other possible successors/predecessors near the same release.
    for cost in (abs(silent), abs(silent) + 0.03 * abs(p - p[:, None])):
        cost = np.where(elapsed > 0.035, cost, np.inf)
        candidate = cost[dest, src, None]
        columns.extend(
            [(cost[dest] < candidate).sum(axis=1), (cost.T[src] < candidate).sum(axis=1)]
        )
    for key in ("emb", "hidden", "prob", "shape"):
        f = d[key][idx].astype(float)
        f /= np.maximum(1e-8, np.linalg.norm(f, axis=1, keepdims=True))
        gram = f @ f.T
        columns.append(gram[dest, src])
        for select in (src, dest):
            index = (order[None, :] != select[:, None]) & (abs(a[None, :] - a[select, None]) < 0.9)
            columns.append(np.sum(index & (gram[select] > gram[dest, src, None]), axis=1))
    return np.column_stack(columns), src, dest


def predict_links(model, d):
    x, src, dest = pair_features(d)
    count = len(extract(d)[0])
    scores = np.zeros((count, count))
    if len(x):
        scores[src, dest] = np.clip(
            logit(model.predict_proba(x)[:, 1].clip(0.00001, 0.99999)) + 1, -3.8, 5.0
        )
    return scores


@lru_cache(maxsize=4)
def permutations(size):
    return np.asarray(list(itertools.permutations(range(4), size)))


def voices(notes, unary, links, weight=1.0, beam=48):
    """Beam over a four-line matching of attacks, keeping identities at crossings."""
    pitch = np.array([n.p for n in notes] + [0])
    tick = np.array([n.x for n in notes])
    end = np.array([n.y for n in notes] + [-1])
    starts = np.array([n.a for n in notes] + [-100])
    releases = np.array([n.b for n in notes] + [-100])
    edges = np.pad(links, ((0, 1), (0, 0)))
    # An empty slot has no predecessor. It is not a low note.
    state = np.full((1, 4), len(notes), int)
    score = np.array([0.0])
    history = []
    emit = np.log(unary + 0.01) * 1.5
    emit -= np.maximum(np.array([55, 55, 48, 36]) - pitch[:-1, None], 0) * 3
    for t in np.unique(tick):
        ids = np.flatnonzero(tick == t)
        choices = permutations(len(ids))
        old = state[:, choices]
        gap = starts[ids] - releases[old]
        leap = abs(pitch[old] - pitch[ids])
        change = weight * edges[old, ids] - 0.06 * leap * np.exp(-np.maximum(gap, 0) / 0.4)
        change -= np.minimum(4, np.maximum(0, -gap - 0.035) * 15)
        local = (change + emit[ids, choices]).sum(axis=2)
        candidates = np.broadcast_to(state[:, None, :], (*local.shape, 4)).copy()
        candidates[:, np.arange(len(choices))[:, None], choices] = ids
        candidates = candidates.reshape(-1, 4)
        values = (score[:, None] + local).ravel()
        # Overlapping positions are allowed. Penalize crossings mildly.
        sounding = end[candidates] > t
        for i, j in itertools.combinations(range(4), 2):
            diff = pitch[candidates[:, j]] - pitch[candidates[:, i]]
            mask = sounding[:, i] & sounding[:, j] & (diff > 0)
            values[mask] -= 0.56 + 0.035 * diff[mask]
        ranked = np.argsort(-values)
        keys = np.ascontiguousarray(candidates[ranked]).view(f"V{candidates.strides[0]}").ravel()
        take = ranked[np.sort(np.unique(keys, return_index=True)[1])[:beam]]
        state = candidates[take]
        score = values[take]
        history.append((ids, choices[take % len(choices)], take // len(choices)))
    result = {}
    k = 0
    for ids, chairs, prev in reversed(history):
        result.update(zip(ids, chairs[k], strict=True))
        k = prev[k]
    return result
