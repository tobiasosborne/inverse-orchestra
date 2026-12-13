"""Cues from repeated note contours and the motion of anonymous lines."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .pulse import FPS


def rows(events):
    if not isinstance(events, np.ndarray):
        events = list(events)
        if events and hasattr(events[0], "start"):
            # Integer labels only partition attacks. Instrument names, roster
            # and register expectations are unavailable to the match score.
            ids = {}
            events = [
                (e.start, e.end, e.pitch, ids.setdefault(getattr(e, "chair", None), len(ids)))
                for e in events
            ]
    a = np.asarray(events, float)
    if a.ndim != 2 or not len(a) or a.shape[1] not in (3, 4):
        raise ValueError("Expected start, end, pitch and optional anonymous line")
    if a.shape[1] == 3:
        a = np.column_stack((a, np.zeros(len(a))))
    if not np.isfinite(a).all() or np.any(a[:, 1] <= a[:, 0]):
        raise ValueError("Expected finite attacks with positive durations")
    return a[np.argsort(a[:, 0], kind="stable")]


def motifs(events, size=5):
    """Match transposition-invariant runs with similar ratios of adjacent gaps."""
    pairs = []
    for line in np.unique(events[:, 3]):
        t, _, pitch, _ = events[events[:, 3] == line].T
        earlier = defaultdict(list)
        for j in range(len(t) - size + 1):
            delta = np.diff(t[j : j + size])
            if delta.min() < 0.075 or delta.max() > 2.5:
                continue
            key = tuple(np.diff(pitch[j : j + size]))
            if not any(key):
                continue
            shape = np.log(delta)
            shape -= shape.mean()
            matches = [
                i
                for i, other in earlier[key][-8:]
                if t[j] - t[i] >= 0.5 and np.linalg.norm(shape - other) <= 0.60
            ]
            for i in matches:
                pairs.append((t[i], t[j], 1 / len(matches)))
            earlier[key].append((j, shape))
    return np.array(pairs, float).reshape(-1, 3)


def recurrence(pulse, pairs):
    """Favor integer-bar separations, with a second and fourth bar contrast."""
    left, right, weight = pairs.T
    gap = pulse.position(right) - pulse.position(left)
    cache = {}

    def get(width):
        if width not in cache:
            count = gap / width

            def fit(step):
                residual = abs(count - step * np.rint(count / step))
                return np.dot(weight, np.exp(-0.5 * (residual / 0.095) ** 2)) / (weight.sum() + 10)

            cache[width] = 0.45 * fit(1) + 0.15 * fit(4) - 0.25 * fit(2)
        return cache[width]

    return get


def contours(events, length):
    """Arrival strength and count of notes crossing each prospective boundary."""
    a, b, p, lane = events.T
    t = np.arange(length) / FPS
    keep = b - a > 0.16
    crossing = np.searchsorted(np.sort(a[keep]), t - 0.08) - np.searchsorted(
        np.sort(b[keep]), t + 0.08
    )
    begin = np.zeros(len(a))
    for k in np.unique(lane):
        idx = np.flatnonzero(lane == k)
        prev = np.r_[-5, np.maximum.accumulate(b[idx[:-1]])]
        begin[idx] = np.clip(a[idx] - prev, 0, 1)
    bass = np.clip((np.median(p) - p) / 20, 0, 1)
    weights = np.column_stack([np.ones(len(a)), np.sqrt(b - a), begin, bass])
    sig = np.zeros((length, 4))
    np.add.at(sig, np.rint(a * FPS).astype(int).clip(0, length - 1), weights)
    local = gaussian_filter1d(sig, 2.0, axis=0) * 5
    strength = np.log1p(local) @ [0.7, 1.1, 0.9, 0.9]
    return np.column_stack([strength, crossing])
