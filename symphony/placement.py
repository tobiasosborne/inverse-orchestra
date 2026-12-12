"""Place ordered attacks on a score grid without silently merging repetitions."""

from collections import defaultdict
from dataclasses import replace
from itertools import groupby, pairwise

import numpy as np

from .desks import assign
from .quantize import endings, keys, locate, quantized_clock
from .score import PPQ, Bar, Score


def _match(indices, events, grid, time, initial, tolerance):
    """Match as many events as possible in a connected group, once and in order."""
    # A Fenwick tree stores the best path ending strictly before a slot.
    # Updating each event in reverse slot order prevents reusing the event
    # and makes a sustained ostinato linear in length up to a log factor.
    base = indices[0][1]
    size = indices[-1][2] - base
    empty = ((0, 0.0, 0.0, 0), None)
    tree = [empty] * (size + 1)

    def prefix(stop):
        best = empty
        while stop:
            if tree[stop][0] > best[0]:
                best = tree[stop]
            stop -= stop & -stop
        return best

    for i, lo, hi in indices:
        strength = events[i].affinity * events[i].confidence
        for pos in reversed(range(lo, hi)):
            key, history = prefix(pos - base)
            loss = abs(time[pos] - events[i].start) + 0.32 * tolerance * (grid[pos] != initial[i])
            quality = (key[0] + 1, key[1] + strength, key[2] - float(loss), -pos)
            candidate = quality, (i, pos, history)
            j = pos - base + 1
            while j <= size:
                if quality > tree[j][0]:
                    tree[j] = candidate
                j += j & -j
    _, result = prefix(size)
    while result:
        i, pos, result = result
        yield i, int(grid[pos])


def _lane(ids, events, left, right):
    """Connected neighborhoods of competing onset slots on a single key."""
    order = sorted(ids, key=lambda i: events[i].start)
    pending = []
    limit = -1
    for _, simultaneous in groupby(order, key=lambda i: events[i].start):
        i = max(simultaneous, key=lambda j: events[j].affinity * events[j].confidence)
        lo, hi = int(left[i]), int(right[i])
        if lo >= hi:
            continue
        if pending and lo >= limit:
            yield pending
            pending = []
        pending.append((i, lo, hi))
        limit = hi
    if pending:
        yield pending


def ordered(events, grid, time, initial, tolerance):
    """Preserve valid placements and resolve collisions within a fixed time tolerance."""
    onset = np.array([a.start for a in events])
    left = np.searchsorted(time, onset - tolerance - 1.0e-9)
    right = np.searchsorted(time, onset + tolerance + 1.0e-9, side="right")
    rows = defaultdict(list)
    for i, event in enumerate(events):
        rows[event.chair, event.pitch].append(i)
    out = np.full(len(events), -1)
    original = np.searchsorted(grid, initial)
    for ids in rows.values():
        for group in _lane(ids, events, left, right):
            idx = [i for i, _, _ in group]
            ix = original[idx]
            if ((ix >= left[idx]) & (ix < right[idx])).all() and (np.diff(ix) > 0).all():
                out[idx] = initial[idx]
            else:
                for i, tick in _match(group, events, grid, time, initial, tolerance):
                    out[i] = tick
    missing = {}
    for i in np.flatnonzero(out < 0):
        missing[int(i)] = "out_of_range" if left[i] == right[i] else "same_key_conflict"
    return out, missing


def _fast_repetitions(players, starts, missing, initial, slots, timing, edges, tolerance):
    """Offer finer values just to a repeated key whose local grid ran out."""
    requested = {
        (players[i].chair, players[i].pitch)
        for i, reason in missing.items()
        if reason == "same_key_conflict"
    }
    lanes = defaultdict(list)
    for i, attack in enumerate(players):
        key = attack.chair, attack.pitch
        if key in requested:
            lanes[key].append(i)
    for indices in lanes.values():
        onset = np.unique([players[i].start for i in indices])
        # Do not separate duplicate claims of one onset into a fictitious run.
        region = set()
        for i in indices:
            if i not in missing:
                continue
            t = players[i].start
            if (
                np.searchsorted(onset, t + 0.40) - np.searchsorted(onset, t - 0.40, side="right")
                < 4
            ):
                continue
            origin = edges[np.searchsorted(edges, initial[i], side="right") - 1]
            region.add(int(origin + (initial[i] - origin) // PPQ * PPQ))
        if not region:
            continue
        subset = tuple(players[i] for i in indices)
        for step in (3, 2):
            new = np.concatenate([np.arange(t, t + PPQ, step) for t in sorted(region)])
            grid = np.union1d(slots[:-1], new[new < edges[-1]])
            times = np.interp(grid, *np.array(timing).T)
            result, rejected = ordered(subset, grid, times, initial[indices], tolerance)
            if np.count_nonzero(result >= 0) > np.count_nonzero(starts[indices] >= 0):
                starts[indices] = result
                for idx, i in enumerate(indices):
                    if idx in rejected:
                        missing[i] = rejected[idx]
                    else:
                        missing.pop(i, None)
            if not rejected:
                break
    # Extra slots that no player chose do not enter duration estimation.
    return np.union1d(slots, starts[starts >= 0])


def _entries(events, starts, slots, timing, tolerance, separate):
    """Separate an audible sequence from a chord, preserving all simultaneous notes."""
    lines = defaultdict(lambda: defaultdict(list))
    for i in np.flatnonzero(starts >= 0):
        lines[events[i].chair][starts[i]].append(int(i))
    grid = slots[:-1]
    time = np.interp(grid, *np.array(timing).T)
    audit = []
    for groups in lines.values():
        ticks = sorted(groups)
        low = -1
        for start, upper in zip(ticks, [*ticks[1:], slots[-1]], strict=True):
            ids = groups[start]
            if len(ids) > 1:
                ids.sort(key=lambda i: events[i].start)
                a = [events[i] for i in ids]
                sequential = all(
                    left.start < right.start and left.end <= right.start + 0.012
                    for left, right in pairwise(a)
                )
                kind = "overlap"
                if sequential:
                    kind = "unresolved_order"
                    if separate:
                        choices = []
                        for i, e in zip(ids, a, strict=True):
                            lo = max(
                                grid.searchsorted(low, side="right"),
                                time.searchsorted(e.start - tolerance),
                            )
                            hi = min(
                                grid.searchsorted(upper),
                                time.searchsorted(e.start + tolerance, side="right"),
                            )
                            choices.append((i, int(lo), int(hi)))
                        if all(lo < hi for _, lo, hi in choices):
                            trial = dict(_match(choices, events, grid, time, starts, tolerance))
                            if len(trial) == len(ids):
                                for i in ids:
                                    starts[i] = trial[i]
                                kind = "separated"
                audit.append({"attacks": ids, "tick": int(start), "decision": kind})
            low = max(starts[ids])
    return audit


def place(events, clock, *, keep_desks=True, tolerance=0.135, separate_releases=False):
    """Return a written draft plus explicit decisions for every performance observation.

    Fixed player assignments are the default. When only sections are known,
    ask for the desk allocator before resolving repeated keys on each desk.
    """
    events = tuple(events)
    if not events or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected attacks and a finite nonnegative tolerance")
    edges, timing = quantized_clock(clock)
    initial, slots = locate(events, clock, edges)
    players = events if keep_desks else assign(events, initial)
    times = np.interp(slots[:-1], *np.array(timing).T)
    starts, missing = ordered(players, slots[:-1], times, initial, tolerance)
    if missing:
        slots = _fast_repetitions(
            players, starts, missing, initial, slots, timing, edges, tolerance
        )
    coincidences = _entries(players, starts, slots, timing, tolerance, separate_releases)
    keep = np.flatnonzero(starts >= 0)
    if not len(keep):
        raise ValueError("No onset can be placed within the proposed score clock")
    subset = tuple(players[i] for i in keep)
    signatures = keys(subset, starts[keep], edges)
    bars = tuple(
        Bar(int(a), int(b), int(n), int(d), k, mode)
        for a, b, (n, d), (k, mode) in zip(
            edges[:-1], edges[1:], clock.meters, signatures, strict=True
        )
    )
    notes = (
        replace(n, attack=int(keep[n.attack])) for n in endings(subset, starts[keep], slots, clock)
    )
    score = Score(bars, timing, players, tuple(sorted(notes, key=lambda n: (n.start, n.attack))))
    if {n.attack for n in score.notes} != set(keep):
        raise ValueError("A selected attack was lost in duration assignment")
    audit = score.validate_evidence(tolerance)
    audit["proposed"] = len(players)
    audit["same_desk_groups"] = coincidences
    audit["unwritten"] = [{"attack": i, "reason": reason} for i, reason in missing.items()]
    audit["relocated"] = [
        {"attack": int(i), "from": int(initial[i]), "to": int(starts[i])}
        for i in keep
        if starts[i] != initial[i]
    ]
    return score, audit
