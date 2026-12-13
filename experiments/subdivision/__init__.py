"""Re-notate confident ternary runs with all acoustic events and bar clocks fixed."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from .rhythm import infer


def _keep_order(starts, original, lanes):
    """Reject disputed moves locally until every repeated pitch retains its order."""
    for indices in lanes.values():
        if len(indices) < 2:
            continue
        while True:
            conflicts = np.flatnonzero(np.diff(starts[indices]) <= 0)
            if not len(conflicts):
                break
            for i in conflicts:
                a, b = indices[i : i + 2]
                starts[a], starts[b] = original[a], original[b]


def _write(score, starts, stops):
    """Keep initial voice numbers whenever the new spans allow it."""
    occupancy = defaultdict(dict)
    notes = []
    for i in sorted(range(len(starts)), key=lambda i: (starts[i], score.notes[i].voice, i)):
        note = score.notes[i]
        chair = score.attacks[note.attack].chair
        grid = occupancy[chair]
        a, b = int(starts[i]), int(stops[i])
        voice = note.voice
        if voice in grid and grid[voice][1] > a and grid[voice] != (a, b):
            voice = 1
            while voice in grid and grid[voice][1] > a and grid[voice] != (a, b):
                voice += 1
        grid[voice] = (a, b)
        notes.append(replace(note, start=a, stop=b, voice=voice))
    return replace(score, notes=tuple(sorted(notes, key=lambda x: (x.start, x.attack))))


def revise(score, *, pooled=False, transition=1.65, lengths=True, tolerance=0.135):
    """Move only notes close to supported grid points and never add or delete one."""
    if not 0 < tolerance <= 0.3:
        raise ValueError("Expected an acoustic tolerance in seconds")
    if not score.notes:
        return score, {"proposed": 0, "moved": 0, "resized": 0}
    hop, origin, pos, states = infer(score, pooled=pooled, transition=transition)
    original = np.array([n.start for n in score.notes])
    ends = np.array([n.stop for n in score.notes])
    step = np.maximum(1, hop)
    snap = origin + step * np.rint((pos - origin) / step).astype(int)
    valid = (
        (hop > 0) & (snap >= 0) & (snap < score.bars[-1].stop) & (abs(snap - pos) <= 0.45 * step)
    )
    time = np.array([a.start for _, a in score.rows()])
    valid &= abs(score.time(snap.clip(0, score.bars[-1].stop)) - time) <= tolerance
    starts = np.where(valid, snap, original)
    lanes = defaultdict(list)
    by_chair = defaultdict(list)
    for i, (_, a) in enumerate(score.rows()):
        lanes[a.chair, a.pitch].append(i)
        by_chair[a.chair].append(i)
    for indices in lanes.values():
        indices.sort(key=original.__getitem__)
    _keep_order(starts, original, lanes)
    valid &= starts == snap
    # Keep untouched notes verbatim. Compare the old endpoint, a rearticulation
    # on the following slot, and a rounded multiple for longer notes.
    stops = ends + starts - original
    if lengths:
        candidate = np.minimum(starts + step, score.bars[-1].stop)
        duration = score.time(candidate) - score.time(starts)
        contact = np.array([a.end - a.start for _, a in score.rows()])
        for group in by_chair.values():
            present = set(starts[group])
            for i in group:
                if not valid[i]:
                    continue
                a, b = starts[i], step[i]
                regular = a + b in present or a - b in present
                if regular and (
                    contact[i] <= 1.55 * duration[i] or ends[i] - original[i] <= 1.25 * b
                ):
                    stops[i] = a + b
                else:
                    stops[i] = a + b * max(1, round((ends[i] - a) / b))
    stops = np.minimum(stops, score.bars[-1].stop)
    for ids in lanes.values():
        if len(ids) > 1:
            stops[ids[:-1]] = np.minimum(stops[ids[:-1]], starts[ids[1:]])
    moved = starts != original
    resized = (stops - starts) != (ends - original)
    result = score if not np.any(moved | resized) else _write(score, starts, stops)
    if {n.attack for n in result.notes} != {n.attack for n in score.notes}:
        raise ValueError("Rhythm change altered attack inventory")
    before = set(score.alignment(tolerance)["outside"])
    if not set(result.alignment(tolerance)["outside"]) <= before:
        raise ValueError("Newly unsupported acoustic onset")
    report = {
        "proposed": len(score.notes),
        "accepted": int(valid.sum()),
        "pulse_counts": states,
        "moved": int(moved.sum()),
        "resized": int(resized.sum()),
        "deferred": int(((hop > 0) & ~valid).sum()),
        "outside": len(before),
    }
    return result, report
