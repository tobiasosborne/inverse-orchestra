"""Distinguish a count-in, a full measure with rests and a sounding pickup."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Head:
    seconds: float
    first: float
    trim: float
    echoed: float
    similarity: float
    join: float
    rejected: int


def _match(g, start, size=9):
    """Align the first few pitch sets to later returns with similar articulation."""
    count = len(g.times) - size
    if count < start + size + 1 or np.sum(g.chords[start : start + size].any(axis=0)) < 4:
        return None, 0.0
    onset = np.log(np.diff(g.times))
    normalized = g.chords / np.linalg.norm(g.chords, axis=1, keepdims=True)
    similarity = np.zeros(count)
    for k in range(size):
        same = normalized[k : k + count] @ normalized[start + k]
        shape = np.exp(-((onset[k : k + count] - onset[start + k]) ** 2) / 0.2)
        similarity += 0.72 * same + 0.28 * shape
    similarity[: start + size] = 0
    best = int(np.argmax(similarity))
    return best, float(similarity[best] / size)


def locate(seed, g):
    """Infer an elapsed origin in seed quarters. A downbeat need not be tick zero."""
    q = seed.position(g.times)
    start = 0
    # Ignore detached cues well before the physical start of this clock.
    if q[0] < -1.25:
        at = np.searchsorted(q, -0.22)
        if at < len(q) and abs(q[at]) < 0.24 and q[at] - q[at - 1] > 1.20:
            start = int(at)
    # A quiet overlapping pitch at the audio boundary can precede the
    # first supported entrance. This does not discard the detected note.
    if (
        start == 0
        and len(q) > 1
        and g.times[0] < 0.16
        and g.relative_level[0] < 0.04
        and g.relative_level[1] > 0.10
        and g.times[1] - g.times[0] > 0.4
        and g.durations[0] > g.times[1] - g.times[0]
    ):
        start = 1
    first = float(q[start])
    trim = round(2 * first) / 2
    echoed = trim
    other, strength = _match(g, start)
    join = 0.0
    if other is not None and strength >= 0.90:
        a = q[start : start + 9]
        b = q[other : other + 9]
        shift = a - b + b[0]
        anchor = np.median(shift[-3:])
        if np.ptp(shift[-3:]) < 0.30 and abs(anchor - first) < 1.50:
            echoed = round(float(anchor) * 2) / 2
            join = float(a[-2])
    return Head(float(g.times[start]), first, trim, echoed, strength, join, start)


def origin(seed, head, echo=True):
    """Keep short conventional upbeats already included in a complete measure."""
    value = head.echoed if echo else head.trim
    if not value:
        return 0.0
    remaining = seed.bars[1] - head.first
    if (
        not seed.pickup
        and 0 < remaining <= 1.2
        and head.first > 0
        and head.echoed == head.trim
        and not head.rejected
    ):
        return 0.0
    return value
