"""Select musical opening evidence without changing the note hypotheses."""

from itertools import pairwise

import numpy as np

from experiments.conductor.acoustics import FPS, rows


def note_rows(events):
    if not isinstance(events, np.ndarray):
        events = list(events)
        if events and hasattr(events[0], "start"):
            events = [(a.start, a.end, a.pitch) for a in events]
    values = np.asarray(events, dtype=float)
    if values.ndim == 2 and values.shape[1] in (3, 4):
        # Meter sees no instrument identities, including any acoustically
        # predicted assignments in the optional fourth column.
        values = np.column_stack((values[:, :3], np.zeros(len(values))))
    return rows(values)


def _groups(notes, stop):
    boundaries = [0]
    for i in range(1, stop):
        if notes[i, 0] - notes[boundaries[-1], 0] >= 0.065:
            boundaries.append(i)
    boundaries.append(stop)
    return [notes[i:j] for i, j in pairwise(boundaries)], boundaries


def _count_in(notes):
    """Find a short repeated cue followed by a clearly different entrance."""
    bound = min(len(notes), 64, np.searchsorted(notes[:, 0], notes[0, 0] + 8.0))
    groups, boundaries = _groups(notes, max(1, bound))
    cue = np.unique(groups[0][:, 2])
    if len(cue) != 1 or len(groups) < 4:
        return 0
    pitch = cue[0]
    count = next((i for i, items in enumerate(groups) if np.any(items[:, 2] != pitch)), len(groups))
    if not 3 <= count <= 12 or count == len(groups):
        return 0
    rhythm = np.diff([g[0, 0] for g in groups[:count]])
    period = float(np.median(rhythm))
    if not 0.22 <= period <= 1.65 or np.median(abs(rhythm - period)) > 0.12 * period:
        return 0
    # The next onset must separate from the repeated cue, start an
    # ensemble chord, and move substantially away from the cue pitch.
    start = boundaries[count]
    next_group = notes[start : np.searchsorted(notes[:, 0], notes[start, 0] + 0.09)]
    tail = notes[start : np.searchsorted(notes[:, 0], notes[start, 0] + 3.0 * period)]
    gap = notes[start, 0] - groups[count - 1][0, 0]
    if (
        gap < 1.27 * period
        or notes[start, 0] - groups[count - 1][:, 1].max() < 0.26 * period
        or len(np.unique(next_group[:, 2])) < 2
        or np.any(next_group[:, 2] == pitch)
        or abs(np.median(next_group[:, 2]) - pitch) < 11
        or np.mean(tail[:, 2] == pitch) > 0.12
        or np.median(notes[:start, 1] - notes[:start, 0]) > 0.82 * period
    ):
        return 0
    return start


def prepare(d, events):
    notes = note_rows(events)
    boundary = _count_in(notes)
    supported = notes[boundary:]
    acoustic = {"beat": np.asarray(d["beat"])}
    if "env" in d:
        env = np.asarray(d["env"]).copy()
        guard = max(0, round((supported[0, 0] - 0.20) * FPS))
        # Below the first pitched entrance, the envelope may include room
        # noise or a cue. Its level cannot establish a cut through score time.
        env[:guard] = 0
        acoustic["env"] = env
    return acoustic, supported, boundary
