"""Anonymous, frame-synchronous rhythm evidence. No score or catalogue input."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.special import expit

FPS = 50


def rows(events):
    if not isinstance(events, np.ndarray):
        events = list(events)
        if events and hasattr(events[0], "start"):
            events = [(e.start, e.end, e.pitch, e.part) for e in events]
    values = np.asarray(events, float)
    if values.ndim != 2 or not len(values) or values.shape[1] != 4:
        raise ValueError("Expected onset, release, pitch and player rows")
    if not np.isfinite(values).all() or np.any(values[:, 0] >= values[:, 1]):
        raise ValueError("Expected finite events with positive duration")
    return values[np.argsort(values[:, 0], kind="stable")]


def layers(notes):
    """Collapse player identities for the two-layer pulse proposal.

    Give the lowest regular line the accompanist role. With no stable
    register separation, use the lower part of the pitch distribution.
    """
    _, _, pitch, part = notes.T
    valid = [k for k in np.unique(part) if np.sum(part == k) >= 0.05 * len(notes)]
    register = {k: np.quantile(pitch[part == k], 0.25) for k in valid}
    if register and np.ptp(list(register.values())) > 4:
        low = part == min(register, key=register.get)
    else:
        low = pitch <= np.quantile(pitch, 0.35)
    return np.column_stack((notes[:, :3], ~low))


@dataclass
class Evidence:
    notes: np.ndarray
    logits: np.ndarray
    maps: np.ndarray
    chroma: np.ndarray
    peaks: tuple
    start: float
    stop: float
    length: float

    def frame(self, t):
        return np.rint(np.asarray(t) * FPS).astype(int).clip(0, self.maps.shape[1] - 1)


def evidence(d, events):
    notes = rows(events)
    beat = np.asarray(d["beat"], float)
    if beat.ndim != 2 or beat.shape[0] != 2 or beat.shape[1] < 2 or not np.isfinite(beat).all():
        raise ValueError("Expected two finite 50 Hz logit curves")
    n = beat.shape[1]
    length = n / FPS
    a, b, p, k = notes.T
    if a.min() >= length or b.max() <= 0:
        raise ValueError("No attacks inside the pulse evidence")
    i = np.rint(a * FPS).astype(int).clip(0, n - 1)
    j = np.rint(b * FPS).astype(int).clip(0, n - 1)

    def smooth(index, weight):
        z = np.bincount(index, weight, minlength=n)
        return np.log1p(5.5 * gaussian_filter1d(z, 1.35, mode="constant"))

    on = smooth(i, np.ones(len(i)))
    off = smooth(j, np.ones(len(i)))
    low = expit((np.quantile(p, 0.25) - p + 1) / 3)
    bass = smooth(i, low * (0.7 + np.clip((b - a) * 2, 0, 0.7)))

    # Entries after a rest, keeping only the earliest attack of a chord.
    silence = np.zeros(len(a))
    for player in np.unique(k):
        ids = np.flatnonzero(k == player)
        stop = np.maximum.accumulate(b[ids])
        silence[ids] = a[ids] - np.r_[a[0], stop[:-1]]
    entry = smooth(i, np.clip(silence - 0.33, 0, 4))
    entry += smooth(i, np.clip(np.diff(a, prepend=a[0]) - 0.35, 0, 2))

    # Prefix sums avoid a dense time-by-note matrix for long movements.
    changes = np.zeros((n, 12))
    pc = np.rint(p).astype(int) % 12
    np.add.at(changes, (i, pc), 1)
    np.add.at(changes, (j, pc), -1)
    chroma = gaussian_filter1d(changes.cumsum(axis=0), 2, axis=0)
    chroma /= np.maximum(1, np.linalg.norm(chroma, axis=1, keepdims=True))
    novelty = np.zeros(n)
    if n > 12:
        novelty[6:-6] = 0.5 * np.sum((chroma[12:] - chroma[:-12]) ** 2, axis=1)

    start, stop = max(0.0, a.min()), min(length, b.max())
    energy = np.zeros(n)
    if "env" in d:
        env = np.asarray(d["env"], float)
        if env.ndim != 1 or not env.size or not np.isfinite(env).all():
            raise ValueError("Expected a finite 50 Hz amplitude envelope")
        x = np.interp(np.arange(n), np.arange(len(env)), env)
        x /= max(1e-8, np.quantile(x, 0.90))
        active = np.flatnonzero(x > 0.08)
        if len(active):
            start = min(start, active[0] / FPS)
            stop = max(stop, active[-1] / FPS)
        energy = gaussian_filter1d(x, 1.7)
    if stop <= start:
        raise ValueError("No audible span")

    hit, down = expit(beat)
    peaks = tuple(find_peaks(z, distance=9, height=0.16)[0] for z in (hit, down))
    maps = np.stack([on, bass, off, hit, down, energy, entry, novelty])
    maps[3:5] = maximum_filter1d(maps[3:5], size=3, axis=1)
    return Evidence(notes, beat, maps, chroma, peaks, start, stop, length)
