"""Score distinct simultaneous pitches and trace an ordered subset of SATB slots."""

from itertools import combinations, pairwise

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.special import expit

from experiments.singing import FPS, PITCH_MIN

from .model import KEYS

METHODS = ("choir", "votes", "single", "fused", "union", "agreement", "ungated", "sparse")


def signals(network, parts, register):
    """Evidence may come from the network alone or from two independent readers."""
    role, keys, count = network.values()
    sung = 1 - np.prod(1 - role[..., 1:, :], axis=-3)
    estimated = np.sqrt(np.clip(sung * keys, 0, 1))
    notes, voice = parts[..., 0, :, :], parts[..., 1, :, :]
    if notes.shape != keys.shape or register.shape != keys.shape:
        raise ValueError("Unrelated acoustic views")
    pitched = np.clip(notes, 0, 1)
    vote = np.clip(voice, 0, 1)
    vocal = np.clip(0.82 * vote + 0.18 * maximum_filter1d(vote, 9, axis=-1), 0, 1)
    solo = np.sqrt(vocal * register)
    pair = np.sqrt(estimated * vocal)
    # Do multiple estimates agree on a vocal pitch over a phrase?
    anchor = np.maximum(pair, solo).max(axis=-2, keepdims=True)
    persistent = gaussian_filter1d(anchor, 1.1 * FPS, axis=-1, mode="nearest")
    crowded = gaussian_filter1d(
        1 - count[..., 0:1, :] - count[..., 1:2, :], 0.7 * FPS, axis=-1, mode="nearest"
    )
    gate = 0.16 + 0.84 * expit((persistent + 0.065 * crowded - 0.155) / 0.043)
    support = np.sqrt(estimated * pitched)
    blend = 0.36 * estimated + 0.23 * support + 0.23 * vocal + 0.18 * solo
    # The union arm also allows a very strong specialist to work alone.
    return {
        "choir": estimated,
        "votes": vote,
        "single": solo,
        "fused": blend * gate,
        "union": np.maximum(0.70 * estimated, np.maximum(0.85 * vocal, solo)) * gate,
        "agreement": (0.70 * pair + 0.30 * solo) * gate,
        "ungated": blend,
        "sparse": np.sqrt(vocal * (0.6 * estimated + 0.25 * pitched + 0.15 * register)) * gate,
    }


def distinct(raw, *, smooth=True):
    """Suppress nearby pitch smear before allowing up to four winners per instant."""
    if raw.ndim < 2 or raw.shape[-2] != KEYS or not np.isfinite(raw).all():
        raise ValueError("Bad pitch evidence")
    z = raw
    if smooth:
        z = gaussian_filter1d(raw, 1.12, axis=-1, mode="nearest")
        neighbors = maximum_filter1d(z, size=3, axis=-2, mode="constant")
        z = z * np.clip(0.40 + 0.8 * z / (neighbors + 0.01), 0.40, 1.0)
    top = np.partition(z, -4, axis=-2)[..., -4:-3, :]
    kept = np.where(z >= top, z, 0)
    if np.any(np.sum(kept > 0, axis=-2) > 4):
        order = np.argsort(-z, axis=-2, kind="stable")[..., :4, :]
        kept = np.zeros_like(z)
        np.put_along_axis(kept, order, np.take_along_axis(z, order, axis=-2), axis=-2)
    return kept


def choose(z, cut, *, smooth=True):
    active = (z > 0) & (z >= cut)
    if smooth:
        active = (
            median_filter(active.astype(np.int8), size=(*([1] * (z.ndim - 1)), 5), mode="nearest")
            > 0
        )
        # A median across independent pitches could temporarily exceed four.
        over = active.sum(axis=-2) > 4
        if over.any():
            weight = gaussian_filter1d(z, 1, axis=-1, mode="nearest")
            active = distinct(np.where(active, weight, 0), smooth=False) > 0
    return active


def table():
    """Each pitch can fill one slot. Deliberately leave same-pitch doublings unresolved."""
    states = np.zeros((5, 6, 4), int)
    valid = np.zeros((5, 6), bool)
    for k in range(5):
        for i, roles in enumerate(combinations(range(4), k)):
            states[k, i, list(roles)] = np.arange(1, k + 1)
            valid[k, i] = True
    return states, valid


def trace(selected, posterior):
    """Viterbi over the at most six ways to assign an ordered sounding subset."""
    n = selected.shape[-1]
    if selected.shape != (KEYS, n) or n == 0 or posterior.shape != (4, KEYS + 1, n):
        raise ValueError("Incompatible SATB timeline")
    counts = selected.sum(axis=0).astype(int)
    if max(counts) > 4:
        raise ValueError("At most four pitches can be traced")
    keys = np.arange(1, KEYS + 1)
    ordered = np.sort(np.where(selected.T, keys, 0), axis=1)[:, -4:][:, ::-1]
    lookup = np.column_stack([np.zeros(n, int), ordered])
    states, valid = table()
    assignment = lookup[np.arange(n)[:, None, None], states[counts]]
    pitched = assignment > 0
    midi = np.where(pitched, assignment + PITCH_MIN - 1, 0)
    mean = np.array([70, 63, 56, 48])
    prior = -0.5 * ((midi - mean) / 6.7) ** 2
    measured = posterior[np.arange(4), assignment, np.arange(n)[:, None, None]]
    emission = np.where(
        pitched, 0.65 * np.log(0.012 + measured) + prior, 0.35 * np.log(0.08 + measured)
    ).sum(axis=2)
    emission[~valid[counts]] = -1e9
    a, b = midi[:-1, :, None, :], midi[1:, None, :, :]
    change = np.where((a > 0) & (b > 0), 1.25 + 0.14 * abs(a - b), 1.95)
    penalty = np.where(a != b, change, 0.0).sum(axis=3)
    history = np.zeros((n, 6), np.int8)
    best = emission[0]
    for i, cost in enumerate(penalty, 1):
        previous = best[:, None] - cost
        history[i] = previous.argmax(0)
        best = emission[i] + previous.max(axis=0)
    ids = np.zeros(n, int)
    ids[-1] = best.argmax()
    for i in range(n - 1, 0, -1):
        ids[i - 1] = history[i, ids[i]]
    return midi[np.arange(n), ids].T.astype(np.int16)


def event_rows(lines, evidence, levels):
    """Seconds, concert pitch, SATB index, support, MIDI start level and end level."""
    rows = []
    for role, line in enumerate(lines):
        boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(line)), len(line)]
        for a, b in pairwise(boundaries):
            pitch = line[a]
            if pitch == 0:
                continue
            support = evidence[pitch - PITCH_MIN, a:b]
            strength = levels[a:b] + 10 * np.clip(support - 0.35, -0.5, 0.6)
            m = min(7, b - a)
            va, vb = np.clip(np.rint([np.median(strength[:m]), np.median(strength[-m:])]), 32, 108)
            rows.append((a / FPS, b / FPS, pitch, role, support.mean(), va, vb))
    return np.asarray(sorted(rows), float).reshape(-1, 7)
