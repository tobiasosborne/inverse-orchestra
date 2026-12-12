"""Observations per count in a bar. A bar always has n counts, even in compound time."""

import numpy as np


def rows(events):
    if not isinstance(events, np.ndarray):
        events = list(events)
        if events and hasattr(events[0], "start"):
            events = [(e.start, e.end, e.pitch) for e in events]
    if not len(events):
        return np.empty((0, 3))
    values = np.asarray(events, float)
    if values.ndim != 2 or values.shape[1] not in (3, 4):
        raise ValueError("Expected start, end and pitch in each row")
    values = values[:, :3]
    if not np.isfinite(values).all() or np.any(values[:, 0] >= values[:, 1]):
        raise ValueError("Expected finite events with positive duration")
    return values


def describe(notes, length):
    """Collapse near-coincident attacks before measuring density and subdivisions."""
    x = notes[np.argsort(notes[:, 0], kind="stable")]
    on, off, pitch = x.T
    duration = off - on
    # Group near attacks into chords. Cap chaining in dense passages by
    # measuring every attack from the first in its cluster.
    heads = [0]
    for i, t in enumerate(on):
        if t - on[heads[-1]] > 0.125:
            heads.append(i)
    group = np.repeat(np.arange(len(heads)), np.diff(np.r_[heads, len(on)]))
    attacks = np.add.reduceat(on, heads) / np.bincount(group)
    gaps = np.diff(attacks)
    # A proxy for harmonic rhythm. Count changes in the attacked pitch-class
    # set at successive occupied half-counts, ignoring octave doublings.
    _, cells = np.unique(np.rint(2 * on), return_inverse=True)
    pc = np.zeros((cells.max() + 1, 12), dtype=bool)
    pc[cells, np.rint(pitch).astype(int) % 12] = True
    change = (pc[1:] ^ pc[:-1]).sum(1) / (pc[1:] | pc[:-1]).sum(1)
    # Release relative to the next attack is an articulation proxy only.
    detached = duration < 0.55 * np.r_[gaps, 0][group]
    values = np.r_[
        np.log2(len(attacks) / length),
        np.log2(np.quantile(gaps, [0.2, 0.5, 0.8])),
        np.log2(np.quantile(duration, [0.2, 0.5, 0.8]).clip(0.06, 16)),
        np.mean(abs(attacks - np.rint(attacks)) < 0.10),
        np.mean(abs(2 * attacks - np.rint(2 * attacks)) < 0.18),
        np.mean(gaps < 0.29),
        np.mean(detached),
        change.sum() / length,
    ]
    return values
