"""Estimate attack evidence from raw mixture views and an untrained voice path.

This branch does not consume any prediction from a supervised chamber
assignment or acceptance head. The existing score is edited only after
these candidate features have been produced and a work-specific fold fit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from experiments.chamber.trajectory import balanced, chairs, emission, trace
from experiments.sections.detect import play_level
from symphony.score import Attack

from .candidates import Neighbors, _feasible, _support
from .challenge import CONTROLS, stimulus, summarize


@dataclass
class Pool:
    primary: tuple
    trials: tuple
    evidence: np.ndarray
    cut: float


def _columns(blocks, attack):
    """Match the closest observation per view; repeated detections get one vote."""
    rows = []
    for view in blocks:
        meta = view["meta"]
        ids = np.flatnonzero(
            (meta[:, 2] == attack.pitch) & (abs(meta[:, 0] - attack.start) < 0.075)
        )
        if len(ids):
            i = ids[np.argmin(abs(meta[ids, 0] - attack.start))]
            rows.append((view, i))
    if not rows:
        raise ValueError("A proposal must have a detector observation")
    return rows


def _extras(blocks, first, after):
    """Keep faint peaks as well as native detections, independent of labels."""
    known = {}
    for n in first:
        known.setdefault(n.pitch, []).append(n.start)
    proposals = {}
    for j, d in enumerate(blocks):
        for i, row in enumerate(d["meta"]):
            a, b, p = map(float, row[:3])
            if a < after or b - a < 0.085 or any(abs(a - t) < 0.085 for t in known.get(p, ())):
                continue
            proposals.setdefault(int(p), []).append((a, j, i))
    for pitch, rows in sorted(proposals.items()):
        group = []
        for a, k, i in sorted(rows):
            if group and a - group[0][0] > 0.075:
                yield pitch, [(blocks[q], z) for _, q, z in group]
                group = []
            if k not in [q for _, q, _ in group]:
                group.append((a, k, i))
        if group:
            yield pitch, [(blocks[q], z) for _, q, z in group]


def _pick(pitch, rows, seats, level, lane):
    a, b = np.median([d["meta"][j, :2] for d, j in rows], axis=0)
    possibilities = []
    for chair in seats:
        if not _feasible(pitch, chair):
            continue
        affinity = _support(rows, chair)
        n = Attack(float(a), float(b), pitch, chair, level(a), 1.0, affinity)
        overlap, links = lane.continuity(n)
        possibilities.append((0.65 * affinity + 0.45 * links - 1.8 * overlap, n))
    return max(possibilities, key=lambda pair: pair[0])[1] if possibilities else None


def _detection(note, rows, lane):
    meta = np.array([v["meta"][i] for v, i in rows])
    repair = np.array([v["repair"][i] for v, i in rows])
    prob = np.mean([v["prob"][i] for v, i in rows], axis=0)
    occ, motion = lane.continuity(note, (note.source,))
    near = abs(lane.start - note.start) < 0.07
    held = (lane.start < note.start + 0.04) & (lane.end > note.start + 0.035)
    if note.source >= 0:
        near[note.source] = held[note.source] = False
    intervals = lane.pitch[held] - note.pitch
    return np.r_[
        float(note.source >= 0),
        len(rows),
        sum(repair > 0),
        repair.max(),
        repair.mean(),
        np.log(0.01 + note.end - note.start),
        note.pitch / 12,
        meta[:, 0].std(),
        meta[:, 1].std(),
        meta[:, 4].max(),
        meta[:, 6].max(),
        meta[:, 4:].mean(0),
        np.mean([d["shape"][i] for d, i in rows], axis=0),
        prob.max(),
        np.linalg.norm(prob),
        _support(rows, note.chair),
        occ,
        motion,
        lane.alias(note),
        sum(near),
        sum(held),
        np.any(abs(intervals) == 1),
        np.any(intervals == 0),
        np.any(intervals == 12),
    ]


def propose(d, blocks, roster, duration):
    """Use a deterministic trajectory for the whole repaired detector list."""
    seats = chairs(roster)
    signal = emission(d, seats)
    line = trace(d, 0.60 * signal + 0.40 * balanced(signal), width=24)
    levels = play_level(d["env"])

    def level(t):
        return int(levels[min(len(levels) - 1, round(float(t) * 50) + 2)])

    primary = tuple(
        Attack(float(a), float(b), int(p), seats[k], level(a), 1.0, 1.0, i)
        for i, ((a, b, p), k) in enumerate(zip(d["notes"], line, strict=True))
    )
    cut = duration / 2
    lane = Neighbors(primary)
    tests = [(n, _columns(blocks, n)) for n in primary if n.start >= cut]
    for pitch, rows in _extras(blocks, primary, cut):
        n = _pick(pitch, rows, seats, level, lane)
        if n is not None:
            tests.append((n, rows))
    return Pool(
        primary,
        tuple(n for n, _ in tests),
        np.array([_detection(n, r, lane) for n, r in tests]),
        cut,
    )


def _summaries(scene, players, note):
    """Challenge the same pitch against semitone and octave alternatives."""
    trials = []
    for offset in (0, -1, 1, -12, 12):
        pitch = note.pitch + offset
        n = replace(note, pitch=pitch)
        voice = players[n.chair]
        fit = scene.offer(n, voice)
        trials.append(fit)
    costs = np.array([t.cost for t in trials])
    # Positive projection onto the fitted waveform at the chosen tuning.
    # This is alternative to a signed residual at a mismatched level.
    h = trials[0]
    amp = h.rendered
    target = scene.target[amp.start : amp.start + len(amp.waveform)]
    norm = amp.gain**2 * float(amp.waveform @ amp.waveform) / max(float(target @ target), 1e-14)
    projection = max(0.0, norm - h.wave) ** 2 / (4 * max(norm, 1e-14))
    if scene.settings.signed_weight == 0:
        projection = 0.0
    gain = np.maximum(0.0, -costs)
    near, octave = max(gain[1:3]), max(gain[3:])
    log = np.log(gain + 0.001)
    return [
        costs[0],
        log[0],
        h.gain,
        np.log(projection + 0.0001),
        np.sqrt(projection),
        gain[0] - near,
        gain[0] - octave,
        log[0] - max(log[1:3]),
        log[0] - max(log[3:]),
    ]


def residuals(y, pool, arm):
    signal, players, start = stimulus(y, pool.primary, arm)
    scene, active = summarize(
        signal, pool.primary, players, start, CONTROLS[arm], sweeps=0 if arm == "alone" else 2
    )
    result = []
    for n in pool.trials:
        r = active[n.source].rendered if n.source in active else None
        if r:
            r.add(scene, -1)
        result.append(_summaries(scene, players, n))
        if r:
            r.add(scene, 1)
    return np.array(result, dtype=float)
