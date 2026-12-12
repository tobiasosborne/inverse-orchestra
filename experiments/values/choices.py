"""Competing note values for one immutable, already assigned orchestral score."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from symphony.score import PPQ

# Include dotted notes, triplets, tied pulses and longer continuations.
VALUES = np.array([3, 4, 6, 8, 9, 12, 16, 18, 24, 30, 32, 36, 42, *range(48, 193, 12)])


@dataclass(frozen=True)
class Choices:
    rows: np.ndarray
    first: np.ndarray
    ticks: np.ndarray
    names: tuple[str, ...]
    features: np.ndarray
    error: np.ndarray

    def choose(self, scores):
        maxima = np.maximum.reduceat(scores, self.first)
        selected = np.flatnonzero(scores == maxima[self.rows])
        return self.ticks[selected[np.r_[True, np.diff(self.rows[selected]) != 0]]]


def _neighbors(score, starts):
    """Previous and following desk entries, with a hard limit on unison overlaps."""
    lines = defaultdict(lambda: defaultdict(list))
    for j, (_, attack) in enumerate(score.rows()):
        lines[attack.chair][starts[j]].append(j)
    prev, nxt, then, limit = np.full((4, len(starts)), -1, int)
    for entries in lines.values():
        seen = {}
        order = sorted(entries)
        for k in reversed(range(len(order))):
            tick = order[k]
            group = entries[tick]
            if k:
                prev[group] = order[k - 1]
            if k + 1 < len(order):
                nxt[group] = order[k + 1]
            if k + 2 < len(order):
                then[group] = order[k + 2]
            for j in group:
                pitch = score.attacks[score.notes[j].attack].pitch
                limit[j] = seen.get(pitch, score.bars[-1].stop)
                seen[pitch] = tick
    return np.where(prev >= 0, starts - prev, -1), nxt - starts, then - nxt, limit - starts


def options(score, starts, unit):
    """Score each value relative to its alternatives, in the note's own tempo."""
    earlier, later, after, room = _neighbors(score, starts)
    k, t = np.array(score.clock).T
    contact = np.array([a.end - a.start for _, a in score.rows()])
    time = np.interp(starts, k, t)
    target = np.interp(time + contact, t, k)
    edges = np.array([0] + [b.stop for b in score.bars])
    bars = np.searchsorted(edges, starts, side="right") - 1
    phase = starts - edges[bars]
    phase[bars == 0] += score.bars[0].full - score.bars[0].stop
    original = np.array([n.stop - n.start for n in score.notes])
    last = np.searchsorted(edges, target)
    # An arbitrary sustain can finish on a barline well beyond the
    # vocabulary. Include the two barlines surrounding the release.
    raw = np.column_stack(
        (
            np.broadcast_to(VALUES, (len(starts), len(VALUES))),
            original,
            earlier,
            later,
            room,
            edges[last] - starts,
            edges[last - 1] - starts,
            np.rint((target - starts) / PPQ).astype(int) * PPQ,
        )
    )
    raw.sort(axis=1)
    valid = (raw > 0) & (raw <= room[:, None]) & (np.diff(raw, axis=1, prepend=0) != 0)
    i = np.nonzero(valid)[0]
    ticks = raw[valid]
    first = np.flatnonzero(np.r_[True, np.diff(i) != 0])
    stop = starts[i] + ticks
    seconds = np.interp(stop, k, t) - time[i]
    ratio = (0.04 + contact[i]) / (0.04 + seconds)
    residual = np.log(ratio)
    gap = np.minimum(abs(residual), 2.0)
    # Cohort evidence: did the same duration recur nearby, and how
    # many of the other concurrent lines also move on this boundary?
    count = Counter(starts)
    intervals = Counter(zip(starts, later, strict=True))

    def votes(table, keys):
        return np.fromiter((table.get(key, 0) for key in keys), float)

    chord = votes(count, starts)[i]
    arrivals = votes(count, stop)
    returns = votes(count, starts[i] - ticks)
    parallel = votes(intervals, zip(starts[i], ticks, strict=True))
    echo = votes(intervals, zip(starts[i] - ticks, ticks, strict=True))
    next_entry = ticks == later[i]
    previous = ticks == earlier[i]
    following = ticks == after[i]
    down = np.isin(stop, edges)
    simple = np.isin(ticks, (3, 6, 12, 24, 48, 96, 192))
    dotted = np.isin(ticks, (9, 18, 36, 72, 144))
    ternary = np.isin(ticks, (4, 8, 16, 32))
    # Thick chords can carry a slow line and a flurry of inner notes.
    # A rhythm's recurrence at a comparable metrical position is another
    # clue to which stream an incoming note belongs to.
    phase_mod = phase % PPQ
    repeats = Counter(zip(phase_mod, later, strict=True))
    frequency = votes(repeats, zip(phase_mod[i], ticks, strict=True))
    fits_triplet = ticks == unit[i]
    starts_off = phase[i] % 3 != 0
    ends_off = (phase[i] + ticks) % 3 != 0
    fits_triplet |= ternary & (((starts_off | ends_off) & next_entry) | (starts_off & previous))
    simple = simple | fits_triplet
    features = {
        "recurrent": np.log1p(np.minimum(12, frequency - next_entry)),
        "long": ticks > 2 * PPQ,
        "truncated": gap * np.minimum(contact[i], 1),
        "sustained": np.minimum(2, seconds) * np.minimum(gap, 1),
        "release": gap,
        "early": np.maximum(0, np.minimum(-residual, 2.0)),
        "very_short": ratio < 0.42,
        "overshoot": ratio > 1.2,
        "contact": np.exp(-0.5 * ((seconds - contact[i]) / (0.045 + 0.13 * seconds)) ** 2),
        "simple": simple,
        "dotted": dotted,
        "short": ticks < 6,
        "quarter": ticks == PPQ,
        "pulse": ticks % PPQ == 0,
        "aligned": phase[i] % ticks == 0,
        "beat_end": (phase[i] + ticks) % PPQ == 0,
        "half_beat_end": ((phase[i] + ticks) % (PPQ // 2) == 0) | fits_triplet,
        "bar_end": down,
        "full_bar": down & (phase[i] == 0),
        "through": (ticks > later[i]) & (later[i] > 0),
        "next": next_entry,
        "previous": previous,
        "following": following,
        "repeat": (next_entry & (previous | following)) | (previous & (stop == edges[-1])),
        "other_ends": np.log1p(parallel - next_entry),
        "fraction": (parallel - next_entry) / chord,
        "other_starts": np.log1p(arrivals),
        "prior_starts": np.log1p(returns),
        "echo": np.log1p(echo),
        "original": ticks == original[i],
    }
    return Choices(
        i,
        first,
        ticks,
        tuple(features),
        np.column_stack(list(features.values())),
        abs(seconds - contact[i]),
    )
