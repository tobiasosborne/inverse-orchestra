"""Beat-synchronous violin and grand-staff piano drafts with a common clock."""

from dataclasses import dataclass

import numpy as np

from orchestra.evidence import Event
from orchestra.notation import Chord, tonality
from orchestra.pulse import Q

from .pulse import infer


@dataclass
class Draft:
    reading: object
    times: np.ndarray
    bars: np.ndarray
    parts: list
    triplets: set
    key: int
    mode: str
    pickup: int


def reading(d, events):
    # A missing pickup displaces every subsequent measure. Consider long
    # earlier attacks supported by the native pass in this notation stage.
    first = events[:, 0].min()
    more = []
    for a, b, p, k in d["base"]:
        if a + 0.24 < first and b - a > 0.17:
            more.append([a, b, p, int(40 <= k < 52 and k != 46)])
    if more:
        events = np.vstack([more, events])
    events = events[np.argsort(events[:, 0], kind="stable")]
    choice = infer(d["beat"].astype(float), events)
    t = choice.beats
    if t[0] - events[0, 0] > max(0.13, 0.32 * np.median(np.diff(t))):
        choice.beats = np.r_[events[0, 0], t]
        choice.phase = (choice.phase + 1) % choice.count
    return choice, events


def grid(choice, events):
    beats = choice.beats
    unit = round(choice.quarters * Q)
    last = np.flatnonzero(beats <= events[:, 0].max() + 0.105)[-1]
    groups = max(1, int(np.ceil((last + 1 - choice.phase) / choice.count)))
    last = groups * choice.count + choice.phase
    if len(beats) <= last:
        dt = np.median(np.diff(beats[-6:]))
        beats = np.r_[beats, beats[-1] + dt * np.arange(1, last + 2 - len(beats))]
    beats = beats[: last + 1]
    bars = np.unique(np.r_[0, np.arange(choice.phase, last + 1, choice.count)]) * unit
    return beats, bars, unit


def positions(events, times, unit):
    a = events[:, 0]
    # Group nearly simultaneous attacks before choosing a shared subdivision.
    groups = []
    for j in np.argsort(a):
        if not groups or a[j] - a[groups[-1][0]] > 0.052:
            groups.append([])
        groups[-1].append(j)
    centers = np.array([np.median(a[g]) for g in groups])
    pos = np.interp(centers, times, np.arange(len(times)))
    group_beat = np.floor(pos + 0.07).clip(0, len(times) - 2).astype(int)
    choices = []
    triplets = set()
    for beat, dt in enumerate(np.diff(times)):
        v = pos[group_beat == beat] - beat
        inner = v[(v > 0.10) & (v < 0.90)]
        # Prefer binary values in simple time except where thirds explain
        # several offbeats better. Respect the written compound pulse.
        step = 3.0
        if unit == Q and len(inner):
            third = np.abs(inner * 3 - (inner * 3).round()) / 3
            straight = np.abs(inner * 4 - (inner * 4).round()) / 4
            if len(inner) >= 2 and np.mean(straight - third) > 0.033:
                step = 2.0 if len(inner) > 3 and dt > 0.55 else 4.0
                triplets.add(beat)
            elif dt > 0.60 and len(inner) >= 3 and np.mean(straight) > 0.062:
                step = 1.5
        choices.extend(np.arange(beat * unit, (beat + 1) * unit, step))
    slots = np.array([*choices, (len(times) - 1) * unit])
    t = np.interp(slots / unit, np.arange(len(times)), times)
    labels = np.zeros(len(events))
    for k, g in enumerate(groups):
        step = group_beat[k]
        duration = times[step + 1] - times[step]
        std = np.clip(duration * 0.085, 0.030, 0.059)
        near = np.argsort(abs(t[:-1] - centers[k]))[:7]
        z = slots[near]
        penalty = np.select(
            [z % unit == 0, z % 6 == 0, z % 3 == 0, z % 4 == 0], [0, 0.50, 1.15, 0.85], default=1.75
        )
        cost = ((t[near] - centers[k]) / std) ** 2 + penalty
        labels[g] = z[cost.argmin()]
    return labels, slots, t, triplets


def hands(chords):
    """Choose one split between hands for every piano chord with continuity."""
    if not chords:
        return [], []
    choices = []
    last = None
    for start, items in chords:
        items = sorted(items, key=lambda v: v[2])
        pitch = np.array([v[2] for v in items])
        opts = []
        for i in range(len(pitch) + 1):
            left, right = pitch[:i], pitch[i:]
            cost = 0.0
            for hand, mid in ((left, 48), (right, 69)):
                if not len(hand):
                    continue
                span = hand[-1] - hand[0]
                cost += 0.35 * np.sum(((hand - mid) / 11) ** 2) + 0.18 * max(0, span - 11) ** 2
            if i and i < len(pitch):
                cost += 0.6 - 0.11 * min(12, pitch[i] - pitch[i - 1])
            centers = (
                np.median(left) if len(left) else None,
                np.median(right) if len(right) else None,
            )
            old = None
            if last:

                def distance(row, centers=centers):
                    value = row[0]
                    for a, b in zip(row[2], centers, strict=True):
                        if a is not None and b is not None:
                            value += 0.055 * min(17, abs(a - b))
                        elif a != b:
                            value += 0.25
                    return value

                best, old = min((distance(row), j) for j, row in enumerate(last))
                cost += best
            opts.append((cost, old, centers, items[:i], items[i:]))
        choices.append((start, opts))
        last = opts
    lower = []
    upper = []
    j = int(np.argmin([r[0] for r in last]))
    for start, opts in reversed(choices):
        _, j, _, bass, treble = opts[j]
        if len(bass):
            lower.append((start, bass))
        if len(treble):
            upper.append((start, treble))
    return upper[::-1], lower[::-1]


def line(grouped, slots, times, unit, violin):
    out = []
    for j, (a, batch) in enumerate(grouped):
        following = grouped[j + 1][0] if j + 1 < len(grouped) else slots[-1]
        q = np.flatnonzero((slots > a) & (slots <= following))
        start = np.interp(a, slots, times)
        limit = np.interp(following, slots, times)
        end = np.quantile([v[1] for v in batch], 0.68)
        duration = slots[q] - a
        standard = np.isin(duration, [3, 4, 6, 8, 9, 12, 18, 24, 36, 48])
        # A played staccato may occupy only a fraction of its written value.
        # Favor continuity when the next attack follows within one beat.
        gate = 1.10 if violin else 1.28
        aim = start + max(0, end - start) * gate
        delta = times[q] - aim
        scale = max(0.065, 0.19 * (limit - start))
        cost = (delta / scale) ** 2 + 0.75 * (~standard) + 0.36 * (slots[q] % 6 != 0)
        cost -= 1.5 * (slots[q] == following)
        # Short key contact on a regular pulse is often an articulation.
        # Avoid writing a sequence of mechanically short notes and tiny rests.
        span = following - a
        if span <= unit and (
            span <= unit / 2 or a % unit == 0 or end - start > 0.32 * (limit - start)
        ):
            b = following
        else:
            minimum = unit if a % unit == 0 else unit / 2 if a % (unit / 2) == 0 else 0
            cost += 2.4 * (duration < minimum)
            cost += 0.9 * (duration < unit * 0.50)
            if a % unit == 0:
                cost += 0.65 * (duration % unit != 0)
            b = slots[q[cost.argmin()]]
        sounding = np.interp(b, slots, times) - start
        detached = bool(
            b - a <= unit and sounding > 0.10 and max(y - x for x, y, *_ in batch) < 0.45 * sounding
        )
        events = tuple(
            Event(float(x), float(y), int(p), 8 if violin else 0, 1.0, 1.0, detached=detached)
            for x, y, p, _ in batch
        )
        out.append(Chord(a, b, events))
    return out


def arrange(d, events):
    choice, events = reading(d, events)
    beats, bars, unit = grid(choice, events)
    starts, slots, times, triplets = positions(events, beats, unit)
    groups = []
    for k in (0, 1):
        unique = {}
        for start, row in zip(starts, events, strict=True):
            if row[3] == k:
                unique.setdefault(start, {})[row[2]] = row
        groups.append([(a, list(v.values())) for a, v in sorted(unique.items())])
    treble, bass = hands(groups[0])
    staffs = [
        line(seq, slots, times, unit, i == 0) for i, seq in enumerate((groups[1], treble, bass))
    ]
    key, mode = tonality([n for staff in staffs for ch in staff for n in ch.notes])
    return Draft(choice, beats, bars, staffs, triplets, key, mode, choice.phase * unit)
