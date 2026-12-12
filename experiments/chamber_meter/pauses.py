"""Compare a silent inserted beat sequence with time spent on a held pause."""

from itertools import pairwise

import numpy as np

from experiments.conductor import Clock


def _note_groups(notes):
    start = [0]
    for i, t in enumerate(notes[:, 0]):
        if t - notes[start[-1], 0] > 0.080:
            start.append(i)
    start.append(len(notes))
    return [notes[i:j] for i, j in pairwise(start)]


def _pause_candidates(clock, evidence):
    notes = evidence.notes
    full = clock.meters[0][0]
    period = float(np.median(np.diff(clock.times) / np.diff(clock.quarters)))
    groups = _note_groups(notes)
    for sounding, resumed in pairwise(groups):
        left, right = np.median(sounding[:, 0]), np.median(resumed[:, 0])
        gap = right - left
        if not max(1.70, 2.7 * period) <= gap <= max(6.7, 7.0 * period):
            continue
        # Require a long sounding group followed by silence. A bar of rest
        # after a short note does not supply evidence for a held pause.
        held = sounding[:, 1].max() - left
        if not max(1.12 * period, 0.44 * gap) <= held <= gap - 0.59 * period:
            continue
        q0, q1 = clock.position([left, right])
        if q1 - q0 <= full + 0.62:
            continue
        inside = np.flatnonzero((clock.bars > q0 + 0.15) & (clock.bars < q1 - 0.15))
        if len(inside) != 1:
            continue
        k = int(inside[0])
        if not 1 < k < len(clock.meters) - 1 or clock.bars[k + 1] - q1 > 1.65:
            continue
        skip = clock.bars[k]
        interior = np.arange(np.ceil(q0 + 0.18), q1 - 0.2)
        mid = evidence.frame(clock.time(interior))
        phase = evidence.frame(clock.time(skip))
        peaks = evidence.maps[3, mid]
        heading = evidence.maps[4, mid]
        pulse = float(0.68 * peaks.mean() + 0.32 * heading.max())
        if (
            pulse > 0.43
            or np.sum(peaks > 0.70) >= 2
            or evidence.maps[4, phase] > 0.32
            or evidence.maps[0, phase] > 0.37
        ):
            continue
        # A synchronized entrance at the following established bar helps
        # distinguish an unsupported boundary from an actual written rest.
        when = clock.time(clock.bars[k + 1])
        entrants = notes[np.abs(notes[:, 0] - when) <= 0.125, 2]
        if len(np.unique(entrants)) < 2:
            continue
        yield q0, q1, k, pulse


def _compress(clock, left, right, boundary, added_half_quarters, pulse):
    old_meter = clock.meters[boundary - 1]
    removed = float(old_meter[0] - added_half_quarters / 2)
    if right - left <= removed + 0.10:
        return None
    old = np.unique(np.r_[clock.quarters, left, right])
    quarters = old - removed * np.clip((old - left) / (right - left), 0.0, 1.0)
    bars = np.delete(clock.bars, boundary)
    bars[boundary:] -= removed
    meters = list(clock.meters)
    del meters[boundary]
    if added_half_quarters:
        meters[boundary - 1] = (2 * old_meter[0] + added_half_quarters, 8)
    return Clock(
        clock.time(old),
        quarters,
        bars,
        tuple(meters),
        clock.pickup,
        score=clock.score + 0.44 + 0.56 * (0.43 - pulse) - 0.22 * abs(added_half_quarters),
        source=clock.source + "/held-pause",
    )


def pause_readings(clock, evidence):
    """Remove an unsupported bar through a hold, retaining odd-meter rivals."""
    meter = clock.meters[0]
    if any(m != meter for m in clock.meters) or meter[1] != 4 or len(clock.meters) < 8:
        return []
    spans = sorted(_pause_candidates(clock, evidence), key=lambda x: x[-1])[:2]
    readings = []
    for a, b, k, pulse in spans:
        for extra in (0, 1, -1):
            candidate = _compress(clock, a, b, k, extra, pulse)
            if candidate is not None:
                readings.append(candidate)
    return readings
