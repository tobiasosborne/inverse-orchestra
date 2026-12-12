"""Resolve neighboring candidates within a section while keeping true doublings."""

from dataclasses import dataclass

import numpy as np

from experiments.sections.detect import play_level
from orchestra.parts import NTRAIN, PARTS, PERC
from symphony.score import Attack, Chair

THRESHOLD = 0.24
DUPLICATE = 0.40


@dataclass(frozen=True)
class Proposals:
    meta: np.ndarray
    support: np.ndarray
    prior: np.ndarray
    present: np.ndarray
    scores: np.ndarray
    together: np.ndarray
    mono: bool
    starts: np.ndarray | None = None
    ends: np.ndarray | None = None


def distinct(meta, present, i, j):
    """Reliable early release and a separate vote within at least one view."""
    if meta[i, 0] > meta[j, 0]:
        i, j = j, i
    start = meta[j, 0] - meta[i, 0]
    gap = meta[j, 0] - meta[i, 1]
    return (
        start >= 0.024
        and gap >= -0.022
        and meta[j, 1] - meta[i, 1] >= 0.024
        and np.any(present[i] & present[j])
    )


def select(o, threshold, *, additional=False, repeats=True):
    """Choose one peak per instrument, retaining close reattacks with independent support."""
    scores = o.scores
    if additional:
        scores = np.column_stack([scores, o.prior[:, NTRAIN:] * o.support[:, None]])
    if not np.isfinite(scores).all() or not 0 < threshold < 1:
        raise ValueError("Invalid section scores or threshold")
    onsets = o.meta[:, 0]
    pitch = o.meta[:, 2].astype(int)
    for k in range(scores.shape[1]):
        if k == PERC:
            continue
        by_pitch = {}
        level = threshold if k < NTRAIN else 0.36
        active = np.flatnonzero(
            (scores[:, k] >= level) & (pitch >= PARTS[k].low) & (pitch <= PARTS[k].high)
        )
        for i in active[np.argsort(-scores[active, k], kind="stable")]:
            p = pitch[i]
            key = int(onsets[i] / 0.067)
            neighbors = [j for cell in (key, key - 1, key + 1) for j in by_pitch.get((p, cell), ())]
            if any(
                abs(onsets[i] - onsets[j]) < 0.067
                and not (repeats and distinct(o.meta, o.present, i, j))
                for j in neighbors
            ):
                continue
            by_pitch.setdefault((p, key), []).append(i)
            yield int(i), k, float(scores[i, k])


def events(
    o, env, *, threshold=THRESHOLD, duplicate=DUPLICATE, additional=False, repeats=True, retime=True
):
    if duplicate is not None and not 0 < duplicate <= 1:
        raise ValueError("Invalid doubling threshold")
    if not len(o.meta):
        return ()
    level = play_level(env)
    result = []
    for i, k, q in select(o, threshold, additional=additional, repeats=repeats):
        start, end, p = o.meta[i, :3]
        if retime and k < NTRAIN and o.starts is not None and o.ends is not None:
            start, end = o.starts[i], o.ends[i, k]
        vel = int(level[min(len(level) - 1, round(start * 50) + 2)])
        twice = duplicate is not None and k < NTRAIN and o.together[i, k] >= duplicate
        for chair in range(1, 3 if twice else 2):
            affinity = q if chair == 1 else min(q, float(o.together[i, k]))
            result.append(
                Attack(
                    float(start),
                    float(end),
                    int(p),
                    Chair(k, chair),
                    vel,
                    float(np.clip(o.support[i], 0, 1)),
                    float(np.clip(affinity, 0, 1)),
                    i,
                )
            )
    return tuple(sorted(result, key=lambda a: (a.start, a.pitch, a.chair)))
