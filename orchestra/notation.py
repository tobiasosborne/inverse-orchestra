"""Orchestral attacks, voice leading, and lossless decomposition of notated time."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .parts import PERC
from .pulse import Grid, Q


@dataclass
class Chord:
    a: int
    b: int
    notes: tuple
    voice: int = 0


@dataclass
class Score:
    grid: Grid
    parts: dict
    key: int
    mode: str
    dynamics: dict

    def rows(self):
        for k, chords in self.parts.items():
            for ch in chords:
                for n in ch.notes:
                    yield k, ch, n


MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def tonality(events):
    # Combine the opening and closing tonal centres with long-run pitch usage.
    duration = max(n.end for n in events)
    hist = np.zeros(12)
    for n in events:
        if n.part != PERC:
            focus = 1 + 3 * np.exp(-n.start / 40) + np.exp((n.end - duration) / 25)
            hist[n.pitch % 12] += n.confidence * min(n.end - n.start, 2.4) ** 0.65 * focus
    hist = (hist - hist.mean()) / max(hist.std(), 1e-4)
    fits = []
    for fifths in range(-6, 7):
        for mode, prof, rel in [("major", MAJOR, 0), ("minor", MINOR, 9)]:
            p = np.roll(prof, 7 * fifths + rel)
            fit = np.dot(hist, (p - p.mean()) / p.std()) - 0.055 * abs(fifths)
            fits.append((fit, fifths, mode))
    return max(fits)[1:]


def synchronize(events, grid):
    """Nearby attacks from different desks pay one rhythmic complexity cost."""
    slots = grid.slots()
    sec = grid.time(slots)
    weight = np.where(slots % Q == 0, 0, np.where(slots % 6 == 0, 0.28, 0.61))
    i = 0
    while i < len(events):
        t = events[i].start
        beat = int(grid.tick(t) // Q)
        per = np.diff(grid.times[max(0, beat - 1) : beat + 2]).mean()
        j = i + 1
        while j < len(events) and events[j].start - t < min(0.087, 0.16 * per):
            j += 1
        group = events[i:j]
        x = np.average([e.start for e in group], weights=[e.confidence for e in group])
        loc = np.searchsorted(sec, x)
        choices = np.arange(max(0, loc - 2), min(len(sec) - 1, loc + 2))
        cost = ((sec[choices] - x) / min(0.073, 0.092 * per)) ** 2 + weight[choices]
        a = int(slots[choices[cost.argmin()]])
        for n in group:
            y = np.searchsorted(sec, n.end)
            end = np.arange(max(np.searchsorted(slots, a) + 1, y - 3), min(len(sec), y + 4))
            if not len(end):
                end = np.array([len(sec) - 1])
            delta = (sec[end] - n.end) / min(0.19, 0.178 * per)
            awkward = ((slots[end] - a) % 6 != 0) * 0.32
            fit = delta**2 + 1.6 * weight[end] + awkward
            b = int(slots[end[fit.argmin()]])
            yield a, b, n
        i = j


def allocate(by_time, grid):
    """Partition a section into chord attacks and at most two notated voices.
    Allow an active voice to keep ringing through a different line. Resolve
    overlaps too small for a second line by abutting successive attacks.
    """
    lines = [[], []]
    for a, items in sorted(by_time.items()):
        unique = {}
        for b, n in sorted(items, key=lambda pair: pair[1].confidence):
            unique[n.pitch] = b, n
        items = sorted(unique.values(), key=lambda z: z[0])
        clusters = [items]
        if len(items) > 1:
            gaps = np.diff([b for b, n in items])
            split = gaps.argmax() + 1
            if gaps.max() >= Q and items[split - 1][0] - a < 0.60 * (items[-1][0] - a):
                clusters = [items[:split], items[split:]]
        clusters.sort(key=lambda c: -np.mean([n.pitch for _, n in c]))
        if len(clusters) == 1:
            # Stay on the main line except where a material overlap justifies divisi.
            overlap = [line[-1].b - a if line else -100 for line in lines]
            use = 0
            if overlap[0] >= 6 and overlap[1] < overlap[0]:
                use = 1
            if (
                lines[0]
                and overlap[0] > 0
                and any(n.pitch == p.pitch for n in lines[0][-1].notes for _, p in items)
            ):
                use = 0
            voices = [use]
        else:
            voices = [0, 1]
        for voice, group in zip(voices, clusters):
            line = lines[voice]
            end = group[len(group) // 2][0]
            if line and line[-1].b >= a - 3:
                line[-1].b = a
            line.append(
                Chord(a, end, tuple(sorted([n for _, n in group], key=lambda n: n.pitch)), voice)
            )
    # No overlapping identical key on the same staff (even across voices).
    merged = sorted(lines[0] + lines[1], key=lambda e: (e.a, e.voice))
    prev = {}
    for c in merged:
        for n in c.notes:
            if n.pitch in prev and prev[n.pitch].b > c.a:
                prev[n.pitch].b = c.a
            prev[n.pitch] = c
    return merged


def arrange(events, grid, env):
    by_part = defaultdict(lambda: defaultdict(list))
    for a, b, n in synchronize(events, grid):
        by_part[n.part][a].append((b, n))
    parts = {k: allocate(items, grid) for k, items in by_part.items()}
    key, mode = tonality(events)
    # Dynamics are relative, ensemble-wide estimates. Use a robust level for
    # each bar and require a large change to mark a new dynamic.
    db = 20 * np.log10(env + 1e-7)
    levels = np.percentile(db, [8, 30, 55, 77, 93])
    labels = ["pp", "p", "mp", "mf", "f", "ff"]
    dynamics = {}
    last = None
    for a, b in zip(grid.bars, grid.bars[1:]):
        lo, hi = np.rint(grid.time(np.array([a, b])) * 50).astype(int).clip(0, len(db))
        if hi <= lo:
            continue
        level = np.searchsorted(levels, np.percentile(db[lo:hi], 58))
        if last is None or abs(last - level) >= 2:
            dynamics[int(a)] = labels[level]
            last = level
    return Score(grid, parts, key, mode, dynamics)


# (ticks, written duration, dotted). Respect subdivisions and avoid split
# quarter rests hiding the metre. Tuplet spans are always one complete pulse.
DURATIONS = [
    (48, 1, False),
    (36, 2, True),
    (24, 2, False),
    (18, 4, True),
    (12, 4, False),
    (9, 8, True),
    (6, 8, False),
    (3, 16, False),
]


@dataclass
class Token:
    start: int
    duration: int
    denom: int
    dot: bool
    chord: Chord | None
    tuplet: bool

    @property
    def tie_in(self):
        return self.chord is not None and self.start > self.chord.a

    @property
    def tie_out(self):
        return self.chord is not None and self.start + self.duration < self.chord.b


def tokens(chords, grid, a, b, voice):
    """An exact tiling of [a,b). Both exporters consume these same tokens."""
    active = [ch for ch in chords if ch.b > a and ch.a < b and ch.voice == voice]
    i = 0
    t = int(a)
    while t < b:
        if i < len(active) and active[i].b <= t:
            i += 1
        ch = active[i] if i < len(active) and active[i].a <= t else None
        stop = min(b, ch.b if ch else (active[i].a if i < len(active) else b))
        trip = t // Q in grid.tuplets
        if trip:
            length = min(stop, (t // Q + 1) * Q) - t
            if length not in (4, 8, 12):
                raise ValueError(f"Bad tuplet at {t}")
            yield Token(t, length, {4: 8, 8: 4, 12: 4}[length], False, ch, length != 12)
            t += length
            continue
        for length, denom, dot in DURATIONS:
            if t + length > stop:
                continue
            if any(u in grid.tuplets for u in range(t // Q + 1, (t + length - 1) // Q + 1)):
                continue
            if t % Q != 0 and (t + length - 1) // Q != t // Q:
                continue
            if length >= 18 and (t - a) % 24 and t + length < b:
                continue
            if length == 18 and (t - a) % 24:
                continue
            if length == 9 and t % Q != 0:
                continue
            if length == 6 and t % 6:
                continue
            if not ch and dot and length != b - a:
                continue
            yield Token(t, length, denom, dot, ch, False)
            t += length
            break
        else:
            raise ValueError(f"Cannot represent {t} to {stop} in bar at {a}")
