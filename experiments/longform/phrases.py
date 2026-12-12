"""Reconcile pulse counts between shared, acoustically supported boundaries."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from experiments.conductor.acoustics import FPS
from experiments.conductor.clock import interpolate


@dataclass
class Segment:
    left: float
    right: float
    groups: tuple
    scores: tuple
    votes: tuple


def _last_attack(t, start):
    # Avoid adding a bar when a slightly late attack lands on a boundary.
    return np.searchsorted(t, start + min(0.10, 0.18 * np.median(np.diff(t))))


def complete(e, path):
    """Close the final bar and handle a single stretched opening gesture."""
    t, phase, meter = path.time, path.phase, path.meter
    if len(t) < 3:
        return None
    t = t.copy()
    dt = np.median(np.diff(t[:10]))
    first, last = e.notes[[0, -1], 0]
    if t[0] - first > 0.45 * dt:
        t = np.r_[first, t]
        phase = (phase + 1) % meter
    if 1 < phase < len(t):
        before = e.notes[e.notes[:, 0] < t[phase] - 0.35 * dt]
        between = t[1:phase]
        strength = e.maps[3, e.frame(between)]
        support = any(np.any(abs(before[:, 0] - u) < 0.21 * dt) for u in between)
        if not support and np.max(strength) < 0.35:
            # There is no intervening attack to justify a second pulse.
            t = np.r_[first, t[phase:]]
            phase = 1
    if abs(t[0] - first) < 0.33 * dt and e.maps[3, e.frame(t[0])] < 0.4:
        t[0] = first
    count = max(1, int(np.ceil((_last_attack(t, last) - phase) / meter)))
    end = phase + count * meter
    if end >= len(t):
        t = np.r_[t, t[-1] + np.median(np.diff(t[-6:])) * np.arange(1, end + 2 - len(t))]
    t = t[: end + 1]
    # Let the final pulse ring out instead of creating an empty bar.
    release = e.notes[:, 1].max()
    if release > t[-1]:
        t[-1] = min(release, t[-1] + np.median(np.diff(t)))
    return t, phase


def _anchors(e, paths, meter):
    """Agree on widely supported downbeats. Else retain the entire disputed span."""
    base = paths[0]
    anchors = [[0] * len(paths)]
    tolerance = 0.12
    for i in range(3 * meter, len(base) - 2 * meter, meter):
        if i - anchors[-1][0] < 3 * meter:
            continue
        target = base[i]
        if e.maps[4, e.frame(target)] < 0.65:
            continue
        closest = [int(np.argmin(abs(t[::meter] - target))) * meter for t in paths]
        if all(
            0 < k < len(t) - 1 and abs(t[k] - target) < tolerance and k > prev
            for t, k, prev in zip(paths, closest, anchors[-1], strict=True)
        ):
            anchors.append(closest)
    anchors.append([len(t) - 1 for t in paths])
    return anchors


def _fit(e, t, kind):
    signal = e.maps[3 + kind]
    peaks = e.peaks[kind]
    a, b = np.searchsorted(peaks, t[[0, -1]] * FPS - 3)
    peaks = peaks[a:b]
    if not len(peaks):
        return 0.0
    ix = np.searchsorted(t, peaks / FPS)
    dist = np.minimum(
        abs(t[(ix - 1).clip(0)] * FPS - peaks), abs(t[ix.clip(max=len(t) - 1)] * FPS - peaks)
    )
    recall = np.average(np.exp(-0.5 * (dist / 3.2) ** 2), weights=signal[peaks])
    precision = signal[e.frame(t[:-1])].mean()
    return 2 * recall * precision / max(recall + precision, 1e-8)


def _cost(e, tempo, t, meter, cues):
    """Evaluate the same span of audio regardless of the proposed pulse count."""
    dt = np.diff(t)
    mid = 0.5 * (t[:-1] + t[1:]) * FPS
    duration = tempo.sample(mid)
    conf = tempo.sample(mid, "strength")
    bonus, shift, hold, tones = cues
    idx = e.frame(mid / FPS)
    delta = hold[idx] * (shift[idx] - duration)
    aim = duration + delta
    for start, stop, count in tones:
        mask = (mid >= start * FPS) & (mid < stop * FPS)
        aim[mask] = (stop - start) * FPS / count
        conf[mask] = 1
    tempo_cost = np.minimum(0.45, abs(np.log(dt * FPS / aim))) ** 2
    rate = np.average(tempo_cost * (0.25 + 0.75 * conf), weights=dt)
    smooth = np.mean(np.minimum(abs(np.diff(np.log(dt))), 0.35) ** 2)
    a, b = np.searchsorted(e.notes[:, 0], t[[0, -1]])
    on = e.notes[a:b, 0]
    lattice = 0
    if len(on):
        x = interpolate(on, t, np.arange(len(t)))
        binary = tempo.sample(on * FPS, "binary")
        ternary = tempo.sample(on * FPS, "ternary")
        total = np.cos(4 * np.pi * x) * binary + np.cos(6 * np.pi * x) * ternary
        lattice = np.mean(total / (0.3 + binary + ternary))
    beat = _fit(e, t, 0)
    bar = _fit(e, t[::meter], 1)
    accent = bonus[e.frame(t[:-1:meter])].mean()
    return 0.9 * beat + 1.0 * bar + 0.42 * accent + 1.3 * lattice - 22 * rate - 3.0 * smooth


def reconcile(e, tempo, paths, cues, limit=8):
    """Rank distinct full-movement solutions by joining local alternatives."""
    complete_paths = [complete(e, path) for path in paths]
    valid = [item for item in complete_paths if item is not None]
    if not valid:
        return [], []
    m = paths[0].meter
    t, phase = valid[0]
    # Resolve opening phase separately. A pulse added to the pickup must
    # not shift every subsequent boundary in this search.
    bodies = [u[h:] for u, h in valid if abs(u[h] - t[phase]) < 0.13 and abs(u[-1] - t[-1]) < 1.4]
    if len(bodies) < 2:
        return [(t, phase, 0.0)], []
    joints = _anchors(e, bodies, m)
    beam = [(0.0, [t[:phase]])]
    segments = []
    for left, right in pairwise(joints):
        spans = [u[i : j + 1].copy() for u, i, j in zip(bodies, left, right, strict=True)]
        # Meetings are fixed when ranking alternative pulse counts.
        edges = np.median([s[[0, -1]] for s in spans], axis=0)
        by_count = {}
        for span in spans:
            if span[1] > edges[0] and span[-2] < edges[1]:
                span[[0, -1]] = edges
            else:
                continue
            score = _cost(e, tempo, span, m, cues)
            by_count.setdefault((len(span) - 1) // m, []).append((score, span))
        if not by_count:
            raise ValueError("No compatible pulse paths between landmarks")
        best = []
        for bars, choices in by_count.items():
            value, span = max(choices, key=lambda x: x[0])
            total = value * np.sqrt((edges[1] - edges[0]) / 2) + 0.12 * np.log(len(choices))
            best.append((total, span, bars, len(choices)))
        best.sort(key=lambda x: -x[0])
        segments.append(
            Segment(
                *map(float, edges),
                tuple(k for _, _, k, _ in best),
                tuple(float(v) for v, *_ in best),
                tuple(v for *_, v in best),
            )
        )
        beam = sorted(
            [(cost + v, [*seq, span]) for cost, seq in beam for v, span, *_ in best],
            key=lambda row: -row[0],
        )[:limit]
    result = []
    for score, seq in beam:
        time = np.concatenate([seq[0], *(s[:-1] for s in seq[1:-1]), seq[-1]])
        result.append((time, phase, score))
    return result, segments
