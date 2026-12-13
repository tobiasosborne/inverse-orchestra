"""Frame-synchronous pulse cues from sustained pitches and a proposed solo line."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.special import expit

FPS = 50


@dataclass
class Evidence:
    rows: np.ndarray
    first: float
    end: float
    onset: np.ndarray
    solo: np.ndarray
    bass: np.ndarray
    harmony: np.ndarray
    phrase: np.ndarray
    velocity: np.ndarray
    beat: np.ndarray
    down: np.ndarray
    release: np.ndarray
    rest: np.ndarray

    def frame(self, t):
        return np.rint(np.asarray(t) * FPS).astype(int).clip(0, len(self.onset) - 1)


def rows(events):
    if not isinstance(events, np.ndarray):
        events = list(events)
        if events and hasattr(events[0], "start"):
            events = [
                (e.start, e.end, e.pitch, e.part == 12, e.velocity, e.confidence) for e in events
            ]
    values = np.asarray(events, float)
    if values.ndim != 2 or len(values) < 2 or values.shape[1] not in (4, 6):
        raise ValueError("Expected (start, end, pitch, solo[, velocity, confidence])")
    if values.shape[1] == 4:
        values = np.column_stack([values, np.full(len(values), 76.0), np.ones(len(values))])
    if (
        not np.isfinite(values).all()
        or np.any(values[:, 1] <= values[:, 0])
        or np.any((values[:, 2] < 0) | (values[:, 2] > 127))
        or not np.isin(values[:, 3], [0, 1]).all()
        or np.any((values[:, 5] < 0) | (values[:, 5] > 1))
    ):
        raise ValueError("Invalid acoustic event")
    return values[np.lexsort((values[:, 2], values[:, 0]))]


def _tone_change(on, off, pc, w, n):
    # Compare stable pitch content on the two sides of an attack, ignoring
    # changes in the number of copies of an already prominent pitch class.
    x = np.zeros((n, 12))
    np.add.at(x, (on, pc), w)
    np.add.at(x, (off, pc), -w)
    chroma = np.log1p(2 * np.maximum(0, x.cumsum(axis=0)))
    chroma = gaussian_filter1d(chroma, 3, axis=0)
    chroma /= np.maximum(0.30, np.linalg.norm(chroma, axis=1, keepdims=True))
    novelty = np.zeros(n)
    for lag in (5, 11):
        if n > 2 * lag:
            novelty[lag:-lag] += 0.25 * np.sum(
                (chroma[2 * lag :] - chroma[: -2 * lag]) ** 2, axis=1
            )
    return novelty


def cues(d, events, use_solo=True):
    notes = rows(events)
    if not use_solo:
        notes = notes[notes[:, 3] == 0]
        if len(notes) < 2:
            raise ValueError("Too few accompaniment events for the no-solo control")
    logits = np.asarray(d["beat"], float)
    env = np.asarray(d["env"], float)
    if (
        logits.ndim != 2
        or logits.shape[0] != 2
        or logits.shape[1] < 20
        or not np.isfinite(logits).all()
        or env.ndim != 1
        or not len(env)
        or not np.isfinite(env).all()
    ):
        raise ValueError("Expected finite 50 Hz beat, downbeat and envelope arrays")
    n = logits.shape[1]
    t, b, p, v, vel, confidence = notes.T
    voice = v.astype(bool)
    on = np.rint(t * FPS).astype(int).clip(0, n - 1)
    off = np.rint(b * FPS).astype(int).clip(0, n - 1)
    duration = b - t
    if t[0] >= n / FPS or max(b) <= 0:
        raise ValueError("No events inside the acoustic evidence")

    def smooth(index, weight, width=2.3):
        mass = np.bincount(index, weights=weight, minlength=n)
        return gaussian_filter1d(mass, width, mode="constant") * (width * np.sqrt(2 * np.pi))

    # Very short detections are useful subdivision cues but weak evidence
    # of a fresh bar. Confidence never acts as a hard note filter.
    strength = (0.25 + 0.75 * confidence) * (0.68 + 0.32 * np.clip(vel / 76.0, 0.45, 1.55))
    w = strength * (0.22 + 0.78 * np.minimum(1, duration / 0.50))
    orch = w * (~voice)
    onset = 1 - np.exp(-smooth(on, orch) / 1.3)
    singer = 1 - np.exp(-2 * smooth(on, w * voice, 3.8))
    low = expit((np.quantile(p, 0.26) + 1 - p) / 3)
    bass = 1 - np.exp(-1.3 * smooth(on, orch * low))
    pc = np.rint(p).astype(int) % 12
    harmony = _tone_change(on, off, pc, orch * (1 + 0.5 * low), n)
    harmony *= np.sqrt(np.clip(1.7 * onset, 0, 1))
    release = 1 - np.exp(-smooth(off, orch + 0.7 * w * voice, 3.0) / 1.5)
    silence = np.zeros(len(t))
    for ix in (np.flatnonzero(voice), np.flatnonzero(~voice)):
        if len(ix):
            silence[ix] = np.clip(t[ix] - np.r_[-2, np.maximum.accumulate(b[ix[:-1]])], 0, 1.0)
    silence += np.clip(np.diff(t, prepend=-2) - 0.5, 0, 0.8)
    phrase = 1 - np.exp(-smooth(on, silence * w, 3.5))
    level = np.interp(np.arange(n), np.arange(len(env)), env)
    level = gaussian_filter1d(np.maximum(0, level), 2)
    level /= max(1e-8, np.quantile(level, 0.95))
    local = gaussian_filter1d(level, 30.0)
    velocity = np.clip((level - local) / (0.15 + local), -0.5, 1.5) * onset
    activity = gaussian_filter1d(onset + singer, 10.0)
    rest = np.maximum(
        np.clip((0.13 - minimum_filter1d(level, 16)) / 0.13, 0, 1),
        np.clip((0.12 - activity) / 0.12, 0, 1),
    )
    peak = maximum_filter1d(expit(logits), 3, axis=1)
    beat, down = np.clip((peak - 0.20) / 0.75, 0, 1)
    reliable = (duration > 0.23) & (confidence > 0.35)
    first = t[0]
    if reliable.any():
        i = np.flatnonzero(reliable)[0]
        if i and t[i] - first > 1.8 and max(b[:i]) < t[i] - 0.7:
            first = t[i]
    end = max(b)
    return Evidence(
        notes,
        float(first),
        float(end),
        onset,
        singer,
        bass,
        harmony,
        phrase,
        velocity,
        beat,
        down,
        release,
        rest,
    )
