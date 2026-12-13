"""Pitch-class distributions at several phrase scales. No spelling or key input."""

from dataclasses import dataclass

import numpy as np

from orchestra.parts import PERC
from symphony.score import PPQ


@dataclass(frozen=True)
class Evidence:
    meter: np.ndarray
    notes: np.ndarray

    @classmethod
    def from_score(cls, score):
        bars = np.array([(b.numerator, b.denominator, b.stop - b.start) for b in score.bars], int)
        rows = [
            (
                n.start,
                n.stop,
                a.pitch,
                a.chair.section * 1000 + a.chair.desk,
                a.end - a.start,
                a.confidence,
            )
            for n, a in score.rows()
            if a.part != PERC
        ]
        return cls(bars, np.asarray(rows, dtype=float).reshape(-1, 6))

    @property
    def edges(self):
        return np.r_[0, np.cumsum(self.meter[:, 2])]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-8)


def distributions(data):
    """Discount doublings and repeated notes inside each measure."""
    start, stop, pitch, line, seconds, confidence = data.notes.T
    edges = data.edges
    bar = np.searchsorted(edges, start, side="right") - 1
    n = len(bar)
    index = bar * 12 + pitch.astype(int) % 12
    size = len(data.meter)

    def pool(w):
        return np.bincount(index, weights=w, minlength=size * 12).reshape(size, 12)

    strength = np.clip(confidence, 0.04, 1.0) * np.power((stop - start).clip(2, 72) / PPQ, 0.35)
    strength *= np.power(seconds.clip(0.05, 1.5), 0.18)
    raw = pool(strength)
    if n == 0:
        return np.zeros((size, 7, 12)), np.zeros(size)
    active = np.minimum(1, raw.sum(axis=1) / 3.0)
    # Every vertical sonority can supply a lowest and highest voice.
    _, event = np.unique(start, return_inverse=True)
    lo = np.full(n, 128.0)
    hi = np.full(n, -1.0)
    np.minimum.at(lo, event, pitch)
    np.maximum.at(hi, event, pitch)
    low = pool(strength * (pitch == lo[event]))
    high = pool(strength * (pitch == hi[event]))
    beat = pool(strength * ((start - edges[bar]) % PPQ == 0))
    # Resolution by a semitone is often more informative than frequency alone.
    order = np.lexsort((pitch, start, line))
    prev = np.roll(order, 1)
    valid = (
        (line[order] == line[prev])
        & (start[order] > start[prev])
        & (start[order] - stop[prev] < PPQ)
    )
    shift = np.zeros(n)
    shift[order[valid]] = pitch[order[valid]] - pitch[prev[valid]]
    up = pool(strength * (shift == 1))
    down = pool(strength * (shift == -1))
    ending = np.full(size, -1.0)
    np.maximum.at(ending, bar, start)
    last = pool(strength * (start == ending[bar]))
    profiles = np.stack([raw, low, high, beat, up, down, last], axis=1)
    profiles = np.sqrt(profiles)
    profiles /= np.maximum(1.0, np.linalg.norm(profiles, axis=2, keepdims=True))
    return profiles * active[:, None, None], active


def average(values, radius):
    """Boxcar sums with constant-time updates, including truncated edges."""
    prefix = np.concatenate([np.zeros_like(values[:1]), np.cumsum(values, axis=0)])
    i = np.arange(len(values))
    return prefix[np.minimum(len(values), i + radius + 1)] - prefix[np.maximum(0, i - radius)]


def features(profile):
    """Position one feature per relative pitch, without absolute key indicators."""
    short = unit(average(profile[:, 0], 3))
    medium = unit(average(profile, 14))
    long = unit(average(profile[:, 0], 50))
    return np.concatenate([short[:, None, :], medium, long[:, None, :]], axis=1)


def logits(features, weights):
    """Score all twelve rotations with one shared set of coefficients."""
    rotations = np.stack([np.roll(weights, k, axis=1).ravel() for k in range(12)])
    return features.reshape(len(features), -1) @ rotations.T
