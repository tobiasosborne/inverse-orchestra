"""Competing bar lengths, opening phases and downbeat-supported meter changes."""

import numpy as np

from .clock import Clock
from .paths import cut_paths, free_paths

# Number of pulse intervals in one measure. A single heard pulse can be
# a very fast bar, or the accompaniment can articulate every eighth.
GROUPS = {
    1: ((3, 4), (3, 8), (2, 4), (6, 8), (4, 4)),
    2: ((2, 4), (2, 2), (4, 4), (6, 8), (12, 8)),
    3: ((3, 4), (3, 8), (6, 8), (9, 8), (3, 2)),
    4: ((4, 4), (2, 4), (2, 2), (12, 8)),
    5: ((5, 4),),
    6: ((3, 4), (3, 8), (6, 8), (6, 4)),
    8: ((4, 4),),
    9: ((9, 8),),
    12: ((12, 8),),
}


def extend(t, last):
    if last < len(t):
        return t[: last + 1]
    dt = np.median(np.diff(t[-6:]))
    return np.r_[t, t[-1] + dt * np.arange(1, last + 2 - len(t))]


def accent(e, t):
    on, bass, off, _, down, _, entry, novelty = e.maps[:, e.frame(t)]
    return 2.85 * down + 0.45 * bass + 0.28 * on + 0.18 * off + 0.45 * entry + 0.40 * novelty


def changing(e, t):
    """Parse 2, 3 or 4 beats per bar, paying for changes in bar length.

    Evaluate a sequence of bars on *one* pulse path, without changing
    any attack time. Refuse changes supported by a single new accent.
    """
    if len(t) < 14:
        return
    signal = accent(e, t)
    down = e.maps[4, e.frame(t)]
    if (down > 0.45).sum() < 5:
        return
    n = np.searchsorted(t, e.notes[-1, 0] + 0.09)
    if n < 12:
        return
    groups = (2, 3, 4)
    scores = np.full((n + 4, 3), -np.inf)
    previous = np.full((n + 4, 3), -1, int)
    for i in range(n):
        for j, k in enumerate(groups):
            # Score the complete boundary. A secondary accent in 4/4
            # carries less weight than a strong downbeat.
            cost = 1.65 + 0.18 * (k == 2)
            inside = np.sum(down[i + 1 : i + k])
            secondary = down[i + 2] if k == 4 and i + 2 < n else 0
            reward = signal[i] - cost - 0.6 * inside + 0.55 * secondary
            values = scores[i] - 4.0 * (np.arange(3) != j)
            choice = values.argmax()
            best = values[choice]
            if i < k and best < -1.5 * (i > 0):
                best, choice = -1.5 * (i > 0), -1
            scores[i + k, j] = best + reward
            previous[i + k, j] = choice
    index, j = np.unravel_index(scores[n:].argmax(), (4, 3))
    pos = n + index
    bars = [pos]
    while j >= 0:
        k = groups[j]
        j = previous[pos, j]
        pos -= k
        bars.append(pos)
    bars = np.array(bars[::-1])
    counts = np.diff(bars)
    if len(np.unique(counts)) < 2:
        return
    meter = tuple((int(k), 4) for k in counts)
    pickup = int(bars[0])
    if pickup:
        bars = np.r_[0, bars]
        meter = (meter[0],) + meter
    return Clock(
        extend(t, bars[-1]),
        np.arange(bars[-1] + 1),
        bars,
        meter,
        pickup,
        source="change",
    )


def signatures(k, dt):
    if not 0.47 <= k * dt <= 9.5:
        return
    for num, den in GROUPS[k]:
        unit = 4 * num / (den * k)
        if 0.14 <= dt / unit <= 2.4:
            yield (num, den), unit


def readings(e, source, t, rule=None):
    dt = np.median(np.diff(t))
    first = e.notes[0, 0]
    cut = source == "cut"
    n = len(t) - 1 if cut else max(1, np.searchsorted(t, e.notes[-1, 0] + 0.105))
    z = accent(e, t)
    for k in GROUPS:
        if cut:
            if n % k or n // k < 2:
                continue
            phases = [0]
        elif k <= 4:
            phases = list(range(k))
        elif k > 6 or len(t) < k * 2:
            continue
        else:
            phases = sorted({0, max(range(k), key=lambda h: z[h::k].mean())})
        for meter, unit in signatures(k, dt):
            for phase in phases:
                last = phase + max(1, int(np.ceil((n - phase) / k))) * k
                y = extend(t, last)
                q = np.arange(last + 1) * unit
                bars = q[phase::k]
                pickup = phase * unit
                name = source
                if rule and (meter, k, phase) == (rule.meter, rule.count, rule.phase):
                    name = "joint-rule"
                if not cut and name != "joint-rule" and t[0] - first > max(0.13, 0.37 * dt):
                    # An attack before the first pulse can be on a subdivision.
                    # Add only a representable opening span, preserving all
                    # later downbeats and the ending.
                    before = round((t[0] - first) / dt * unit * 4) / 4
                    if 0 < before <= (k - phase) * unit:
                        y = np.r_[first, y]
                        q = np.r_[0, q + before]
                        bars = bars + before
                        pickup = 0 if before == (k - phase) * unit else pickup + before
                if bars[0] > 0:
                    bars = np.r_[0, bars]
                yield Clock(y, q, bars, (meter,) * (len(bars) - 1), pickup, source=name)


def candidates(e):
    any_path = False
    for source, t, rule in free_paths(e):
        for item in readings(e, source, t, rule):
            any_path = True
            yield item
            if item.source == "joint-rule":
                for rival in (opening(item), faster(e, item)):
                    if rival is not None:
                        yield rival
        varied = changing(e, t)
        if varied is not None:
            yield varied
    for t in cut_paths(e):
        for item in readings(e, "cut", t):
            any_path = True
            yield item
    if not any_path:
        t = e.start + np.arange(5) * max(0.5, (e.stop - e.start) / 4)
        yield Clock(t, np.arange(5), np.array([0, 4]), ((4, 4),), source="sparse")


def opening(c):
    """Compare a short isolated upbeat with an elastic first full bar.

    Keep the next full measure and every subsequent pulse fixed. In the
    rival reading the first two attacks can be a beat and an offbeat.
    """
    if not c.pickup:
        return
    one = np.searchsorted(c.quarters, c.pickup)
    if one != 1 or len(c.bars) < 3:
        return
    after = np.searchsorted(c.quarters, c.bars[2])
    if after <= one:
        return
    t = c.times
    dt = np.median(np.diff(t))
    if t[1] - t[0] >= 0.75 * dt:
        return
    y = np.r_[np.linspace(t[0], t[after], after - one, endpoint=False), t[after:]]
    return Clock(
        y,
        c.quarters[one:] - c.pickup,
        c.bars[1:] - c.pickup,
        c.meters[1:],
        source="opening",
    )


def faster(e, c):
    """Double the count after the pickup. Follow nearby acoustic peaks.

    This compares a pulse tracker with a rival that retains every anchor
    and explains intervening attacks as beats. No global rescaling of the
    pickup or extra sounding time at either end.
    """
    dt = np.diff(c.times)
    if np.median(dt) < 0.36:
        return
    indices = np.flatnonzero(c.quarters[:-1] >= c.pickup)
    t = c.times
    mid = t[indices] + 0.5 * dt[indices]
    # Restrict adjustments to a fraction of each local pulse interval.
    offsets = np.arange(-3, 4)
    where = mid[:, None] + np.minimum(0.02, dt[indices, None] / 24) * offsets
    on, _, _, beat, _, _, _, _ = e.maps[:, e.frame(where)]
    value = 2.5 * beat + 0.45 * on - 0.09 * offsets**2
    mid = where[np.arange(len(mid)), value.argmax(axis=1)]
    new_time = np.sort(np.r_[t, mid])
    unit = c.quarters[-1] - c.quarters[-2]
    first = np.searchsorted(c.quarters, c.pickup)
    points = np.r_[c.quarters[:first], c.pickup + np.arange(len(new_time) - first) * unit]
    bars = np.r_[c.bars, c.bars[1 + int(bool(c.pickup)) :] + c.bars[-1] - c.pickup]
    meter = c.meters[0]
    # At very short triple pulses, prefer eighths. The same timing map
    # remains possible in quarters, a genuine ambiguity in the audio.
    scale = 1.0
    if meter == (3, 4) and np.median(np.diff(new_time)) < 0.25:
        meter, scale = (3, 8), 0.5
    return Clock(
        new_time,
        points * scale,
        bars * scale,
        (meter,) * (len(bars) - 1),
        c.pickup * scale,
        source="faster",
    )
