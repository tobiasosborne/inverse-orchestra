"""Recover interleaved quarters when a pulse tracker changes octave."""

import numpy as np

from experiments.conductor import Clock
from experiments.conductor.acoustics import FPS


def _midpoint(evidence, left, right):
    middle = (left + right) / 2
    width = min(0.070, 0.145 * (right - left))
    center = middle * FPS
    frames = np.arange(
        max(0, int(np.ceil((middle - width) * FPS))),
        min(evidence.maps.shape[1], int(np.floor((middle + width) * FPS)) + 1),
    )
    if not len(frames):
        return middle, 0.0
    on, bass, _, beat = evidence.maps[:4, frames]
    strength = 0.46 * beat + 0.54 * np.tanh(on + 0.20 * bass)
    nearby = np.exp(-0.5 * ((frames - center) / (max(0.025, width) * FPS)) ** 2)
    score = strength * nearby
    best = int(score.argmax())
    # Use the onset only as a gentle correction to the inferred half pulse.
    return 0.60 * middle + 0.40 * frames[best] / FPS, float(score[best])


def _doubled(value, expected):
    return 1.64 <= value / expected <= 2.45


def repair_pulse_octave(clock, evidence):
    """Split sustained interval doublings supported by interleaved attacks.

    Compare against nearby quarter lengths so gradual changes in clock
    speed leave the event grid alone. A pause with no midpoint evidence
    is kept for the original phrasing model.
    """
    meter = clock.meters[0]
    if (
        any(m != meter for m in clock.meters)
        or meter[1] != 4
        or clock.pickup != round(clock.pickup)
        or clock.bars[-1] < 16
    ):
        return None
    t = clock.time(np.arange(round(clock.bars[-1]) + 1))
    intervals = np.diff(t)
    observed = list(intervals[:8])
    repaired = list(t[:9])
    used = []
    i = 8
    while i < len(intervals):
        expected = float(np.median(observed[-6:]))
        j = i
        trial = observed[-6:]
        if _doubled(intervals[i], expected):
            while j < len(intervals) and _doubled(intervals[j], float(np.median(trial[-6:]))):
                trial.append(intervals[j] / 2)
                j += 1
        if j - i >= 3:
            middles, support = zip(
                *[_midpoint(evidence, t[k], t[k + 1]) for k in range(i, j)], strict=True
            )
            if np.mean(np.asarray(support) >= 0.42) >= 0.56:
                for k, middle in enumerate(middles, i):
                    repaired.extend((middle, t[k + 1]))
                    observed.append(intervals[k] / 2)
                used.extend(support)
                i = j
                continue
        repaired.append(t[i + 1])
        observed.append(intervals[i])
        i += 1
    if not used:
        return None
    # Keep whole bars and cover every attack under the completed clock.
    active = np.searchsorted(repaired, evidence.notes[-1, 0] + 0.105)
    width = meter[0]
    pickup = int(clock.pickup)
    count = max(1, int(np.ceil((active - pickup) / width)))
    bars = pickup + np.arange(count + 1) * width
    if pickup:
        bars = np.r_[0, bars]
    end = int(bars[-1])
    if end >= len(repaired):
        step = float(np.median(np.diff(repaired[-7:])))
        repaired.extend(repaired[-1] + step * np.arange(1, end + 2 - len(repaired)))
    time = np.array(repaired[: end + 1])
    score = clock.score + 0.32 + 0.75 * np.mean(used) + min(0.23, len(used) / len(intervals))
    return Clock(
        time,
        np.arange(end + 1, dtype=float),
        bars.astype(float),
        (meter,) * (len(bars) - 1),
        clock.pickup,
        score,
        source=clock.source + "/restored-quarter-pulse",
    )
