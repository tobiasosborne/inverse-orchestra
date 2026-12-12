"""Follow individual lines through chords without conflating two violin desks."""

from collections import defaultdict
from dataclasses import replace
from itertools import permutations

from .score import Chair

# Wind pairs, a brass section and two violin desks may all carry separate lines.
# These are priors, not a supplied work-specific player list.
PAIRS = {0, 1, 2, 3, 4, 5, 6, 8}
SPLIT = {4: 4, 6: 3}


def movement(event, chair, previous):
    strongest = 0.22 * chair
    if previous is None:
        return strongest + 0.6
    gap = event.start - previous.end
    if gap > 0.9:
        return strongest + 0.7
    interval = abs(event.pitch - previous.pitch)
    cost = min(3.0, 0.16 * interval) + min(0.8, abs(gap) * 2.5)
    if gap < -0.12:
        cost += min(2.5, (-gap - 0.12) * 4.0)
    if interval == 0 and gap > -0.08:
        cost -= 0.25
    return strongest + cost


def routes(lines, events, width, limit=20):
    """Beam of possible recent notes in each chair, with backpointers."""
    active = {(-1,) * width: 0.0}
    back = []
    for group in lines:
        # Keep a complete chord by sharing a desk if there are more simultaneous
        # pitches than chairs. Repeated, same-pitch desks always get distinct slots.
        sources = sorted(group, key=lambda i: (-events[i].pitch, events[i].chair.desk))
        lead = sources[:width]
        candidates = {}
        for prev, old in active.items():
            for perm in permutations(range(width), len(lead)):
                cost = old
                state = list(prev)
                for j, (i, k) in enumerate(zip(lead, perm, strict=True)):
                    event = events[i]
                    other = events[prev[k]] if prev[k] >= 0 else None
                    cost += movement(event, k, other)
                    cost += 1.35 * sum(s > k for s in perm[:j])
                    state[k] = i
                key = tuple(state)
                if key not in candidates or cost < candidates[key][0]:
                    candidates[key] = (cost, prev, perm)
        selected = sorted(candidates, key=lambda s: candidates[s][0])[:limit]
        back.append((sources, {s: candidates[s][1:] for s in selected}))
        active = {s: candidates[s][0] for s in selected}
    state = min(active, key=active.get)
    for indices, steps in reversed(back):
        state, perm = steps[state]
        owners = defaultdict(set)
        for i, k in zip(indices[:width], perm, strict=True):
            owners[events[i].pitch].add(k)
            yield i, k + 1
        for i in indices[width:]:
            p = events[i].pitch
            choices = [k for k in range(width) if k not in owners[p]]
            if choices:
                k = min(choices, key=lambda k: abs(events[indices[perm.index(k)]].pitch - p))
                owners[p].add(k)
                yield i, k + 1


def assign(events, starts):
    """Preserve attack indices so dropped or merged observations remain auditable."""
    if len(events) != len(starts):
        raise ValueError("Mismatched acoustic and written onsets")
    grouped = defaultdict(lambda: defaultdict(list))
    for j, (a, x) in enumerate(zip(events, starts, strict=True)):
        grouped[a.part][int(x)].append(j)
    result = list(events)
    for section, groups in grouped.items():
        lines = [groups[x] for x in sorted(groups)]
        count = max(len(v) for v in lines)
        if section not in PAIRS or count <= 1:
            continue
        width = min(SPLIT.get(section, 2), count)
        for i, desk in routes(lines, events, width):
            result[i] = replace(events[i], chair=Chair(section, desk))
    return tuple(result)
