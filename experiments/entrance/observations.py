"""Anonymous pitch groups. Do not look at the notated positions or player labels."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks
from scipy.special import expit


@dataclass(frozen=True)
class Groups:
    times: np.ndarray
    durations: np.ndarray
    chords: np.ndarray
    relative_level: np.ndarray


def rows(events):
    if not isinstance(events, np.ndarray):
        events = list(events)
        if events and hasattr(events[0], "start"):
            events = [(e.start, e.end, e.pitch) for e in events]
    values = np.asarray(events, float)
    if (
        values.ndim != 2
        or len(values) == 0
        or values.shape[1] not in (3, 4)
        or not np.isfinite(values[:, :3]).all()
        or np.any(values[:, 1] <= values[:, 0])
        or np.any((values[:, 2] < 0) | (values[:, 2] > 127))
    ):
        raise ValueError("Expected finite start, end and MIDI pitch")
    return values[np.lexsort((values[:, 2], values[:, 0])), :3]


def observations(d, notes):
    t, end, pitch = notes.T
    starts = [0]
    for i, now in enumerate(t):
        if now - t[starts[-1]] > 0.087:
            starts.append(i)
    ix = np.asarray(starts)
    counts = np.diff(np.r_[ix, len(notes)])
    centers = np.array([np.median(t[j : j + k]) for j, k in zip(ix, counts, strict=True)])
    chords = np.zeros((len(ix), 128))
    chords[np.repeat(np.arange(len(ix)), counts), np.rint(pitch).astype(int)] = 1.0
    durations = np.maximum.reduceat(end - t, ix)
    env = np.asarray(d["env"], float)
    logits = np.asarray(d["beat"], float)
    if (
        env.ndim != 1
        or not len(env)
        or not np.isfinite(env).all()
        or logits.ndim != 2
        or logits.shape[0] != 2
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected a 50 Hz envelope and two finite rows of beat logits")
    env = env / max(1e-8, np.quantile(env, 0.90))
    begin = np.rint(50 * centers).astype(int).clip(0, len(env) - 1)
    stop = (begin + np.rint(50 * np.minimum(durations, 0.25)).astype(int)).clip(begin + 1, len(env))
    integral = np.r_[0, np.cumsum(env)]
    levels = (integral[stop] - integral[begin]) / (stop - begin)
    peaks = tuple(find_peaks(expit(z), distance=10, height=0.30)[0] / 50 for z in logits)
    return Groups(centers, durations, chords, levels), peaks
