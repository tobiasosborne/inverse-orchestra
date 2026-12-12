"""Read a concert score from an anonymous pulse map and sounding attacks."""

import itertools
from collections import defaultdict

import numpy as np

from orchestra.notation import MAJOR, MINOR
from orchestra.parts import PERC

from .desks import assign
from .score import PPQ, Bar, Score, Written, ticks


def quantized_clock(clock):
    edges = np.array([ticks(q) for q in clock.bars])
    pulse = np.unique(np.r_[edges, np.rint(clock.quarters * PPQ).astype(int)])
    timing = tuple((int(x), float(t)) for x, t in zip(pulse, clock.time(pulse / PPQ), strict=True))
    return edges, timing


def keys(events, starts, edges):
    """Use a key path with a cost for changing signature between nearby measures."""
    hist = np.zeros((len(edges) - 1, 12))
    part = np.searchsorted(edges, starts, side="right") - 1
    for a, i in zip(events, part, strict=True):
        if a.part != PERC:
            hist[i, a.pitch % 12] += np.sqrt(min(1.5, a.end - a.start)) * a.confidence
    # At most one measure of evidence per bar, even during heavy doubling.
    hist /= np.maximum(1.0, np.linalg.norm(hist, axis=1, keepdims=True))
    states = [(k, mode) for mode in ("major", "minor") for k in range(-6, 7)]
    fifths = np.array([k for k, m in states])
    profiles = np.array(
        [
            np.roll(MAJOR if m == "major" else MINOR, 7 * k + (9 if m == "minor" else 0))
            for k, m in states
        ]
    )
    profiles -= profiles.mean(1, keepdims=True)
    profiles /= np.linalg.norm(profiles, axis=1, keepdims=True)
    observations = hist @ profiles.T - 0.008 * abs(fifths)
    change = (np.arange(len(states))[:, None] != np.arange(len(states))) * 1.6
    change += 0.12 * abs(fifths[:, None] - fifths)
    dp = observations[0].copy()
    links = []
    for obs in observations[1:]:
        options = dp[:, None] - change
        links.append(options.argmax(0))
        dp = obs + options.max(0)
    index = int(dp.argmax())
    path = [states[index]]
    for link in reversed(links):
        index = link[index]
        path.append(states[index])
    return path[::-1]


def groups(events, clock):
    """Group nearly simultaneous attacks using a tempo-relative tolerance."""
    onset = np.array([e.start for e in events])
    ordered = onset.argsort(kind="stable")
    quarters = clock.position(onset)
    period = clock.time(quarters + 0.5) - clock.time(quarters - 0.5)
    cursor = 0
    while cursor < len(ordered):
        i = ordered[cursor]
        size = min(0.072, max(0.024, 0.135 * period[i]))
        end = cursor + 1
        while end < len(ordered) and onset[ordered[end]] - onset[i] < size:
            end += 1
        ix = ordered[cursor:end]
        weights = [0.15 + events[j].affinity * events[j].confidence for j in ix]
        yield ix, float(np.average(onset[ix], weights=weights)), float(period[i])
        cursor = end


def locate(events, clock, edges):
    """Vote on binary or ternary subdivisions per beat, then place all attacks."""
    batches = list(groups(events, clock))
    centers = np.array([g[1] for g in batches])
    scales = np.clip(0.083 * np.array([g[2] for g in batches]), 0.025, 0.058)
    pos = clock.position(centers) * PPQ
    anchors = []
    phase = []
    # Work backwards so partial opening beats have their correct accent.
    for i, (a, b) in enumerate(itertools.pairwise(edges)):
        n, d = clock.meters[i]
        step = 36 if d == 8 and n % 3 == 0 else 24
        wide = step * np.arange((b - a - 1) // step + 1)
        marks = b - wide[::-1]
        starts = np.r_[a, marks[:-1]]
        anchors.extend(starts.tolist())
        phase.extend((marks - step).tolist())
    anchors = np.r_[np.array(anchors), edges[-1]]
    start = np.zeros(len(events), int)
    index = (np.searchsorted(anchors, pos, side="right") - 1).clip(0, len(anchors) - 2)
    all_slots = []
    for j, (a, b) in enumerate(itertools.pairwise(anchors)):
        ix = np.flatnonzero(index == j)
        origin = phase[j]
        candidates = []
        for step in (3, 4) if b - origin == 24 and len(ix) else (3,):
            grid = np.unique(np.r_[a, np.arange(origin, b, step), b])
            grid = grid[grid >= a]
            if j == len(anchors) - 2:
                grid = grid[grid < b]
            relative = grid - origin
            cost = np.select(
                [relative % 12 == 0, relative % 6 == 0, relative % 8 == 0, relative % 4 == 0],
                [0.0, 0.54, 0.6, 1.3],
                default=1.6,
            )
            cost[grid == b] = 0
            delta = (clock.time(grid / PPQ)[None, :] - centers[ix, None]) / scales[ix, None]
            fit = delta**2 + cost[None, :]
            values = grid[fit.argmin(1)]
            penalty = 1.4 if step == 4 else 0.0
            candidates.append((fit.min(1).sum() + penalty, values, grid))
        _, values, grid = min(candidates, key=lambda z: z[0])
        all_slots.extend(grid[grid < b])
        for h, x in zip(ix, values, strict=True):
            start[batches[h][0]] = x
    return start, np.array([*all_slots, edges[-1]], int)


def endings(events, starts, slots, clock):
    """Choose a written value and an articulation separately for each attack."""
    by_chair = defaultdict(lambda: defaultdict(dict))
    for i, a in sorted(enumerate(events), key=lambda p: p[1].confidence * p[1].affinity):
        by_chair[a.chair][int(starts[i])][a.pitch] = i
    time = clock.time(slots / PPQ)
    at = {int(x): j for j, x in enumerate(slots)}
    common = (3, 4, 6, 8, 9, 12, 16, 18, 24, 36, 48, 72, 96, 144, 192)
    for track in by_chair.values():
        order = sorted(track)
        same = {}
        spans = defaultdict(list)
        for j in reversed(range(len(order))):
            a = order[j]
            following = order[j + 1] if j + 1 < len(order) else int(slots[-1])
            distance = following - a
            # Repeated, evenly spaced notes often share a written value
            # with a separately articulated shortening of the acoustic event.
            regular = distance <= PPQ and (
                (j > 0 and a - order[j - 1] == distance)
                or (j + 2 < len(order) and order[j + 2] - following == distance)
            )
            begin = at[a]
            t = time[begin]
            for p, i in track[a].items():
                item = events[i]
                limit = same.get(p, int(slots[-1]))
                same[p] = a
                nxt = time[at[following]]
                # Strong support for continuity even when a short sounding
                # note is followed by a gap before the next written attack.
                legato = nxt - t
                contact = item.end - item.start
                if following == slots[-1] and following - a > PPQ:
                    span = min(legato, contact)
                else:
                    span = legato
                aim = t + contact
                max_stop = min(
                    at[limit], max(at[following], int(np.searchsorted(time, aim + 0.55)))
                )
                ix = np.arange(begin + 1, max_stop + 1)
                length = slots[ix] - a
                fit = (time[ix] - aim) / max(0.058, 0.22 * contact, 0.12 * span)
                loss = np.minimum(fit**2, 10.0)
                loss += 1.2 * ~np.isin(length, common)
                loss += 0.35 * (slots[ix] % 6 != 0)
                loss += 0.65 * (slots[ix] > following)
                loss -= 1.1 * (slots[ix] == following)
                if following - a <= PPQ and (contact / legato > 0.29 or following - a <= 12):
                    loss -= 1.6 * (slots[ix] == following)
                if following - a >= 12:
                    loss += 1.3 * (length < 6)
                if a % 12 == 0:
                    loss += 0.7 * (length % 6 != 0)
                if regular and contact <= legato * 1.12:
                    loss -= 10.0 * (slots[ix] == following)
                b = int(slots[ix[loss.argmin()]])
                detached = bool(contact < 0.48 * (time[at[b]] - t) and b - a >= 6)
                spans[a, b].append((i, detached))
        # A chord has one common span in one voice. Staggered releases
        # receive additional voices instead of changing every chord member.
        voices = []
        for (start, stop), members in sorted(spans.items()):
            available = [k for k, end in enumerate(voices) if end <= start]
            if available:
                voice = available[0]
                voices[voice] = stop
            else:
                voice = len(voices)
                voices.append(stop)
            for attack, detached in members:
                yield Written(attack, start, stop, voice + 1, detached)


def arrange(events, clock):
    attacks = tuple(events)
    if not attacks:
        raise ValueError("No detected attacks")
    edges, timing = quantized_clock(clock)
    starts, slots = locate(attacks, clock, edges)
    players = assign(attacks, starts)
    signatures = keys(players, starts, edges)
    bars = tuple(
        Bar(int(a), int(b), int(n), int(d), k, mode)
        for a, b, (n, d), (k, mode) in zip(
            edges[:-1], edges[1:], clock.meters, signatures, strict=True
        )
    )
    notes = tuple(sorted(endings(players, starts, slots, clock), key=lambda n: (n.start, n.attack)))
    return Score(bars, timing, players, notes)
