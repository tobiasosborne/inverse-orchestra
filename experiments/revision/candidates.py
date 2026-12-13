"""Small, reversible edits proposed without a score lookup or target alignment."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np

from symphony.score import Attack


@dataclass(frozen=True)
class Edit:
    kind: str
    indices: tuple[int, ...]
    notes: tuple[Attack, ...]
    prior: float
    occupancy: float
    articulation: float
    harmonic: bool
    support: int
    repairs: int

    def span(self, attacks):
        group = self.notes or tuple(attacks[j] for j in self.indices)
        return min(n.start for n in group), max(n.end for n in group)


def _feasible(pitch, chair):
    return chair.part.low <= pitch <= chair.part.high


def _support(rows, chair):
    name = "french_horn" if chair.section == 4 else chair.part.name.lower().replace(" ", "_")
    votes = [
        float(b["prob"][i, list(b["instruments"]).index(name)])
        for b, i in rows
        if name in b["instruments"]
    ]
    return float(np.mean(votes)) if votes else 0.0


def _entries(views, attacks, start):
    """Deduplicate raw detector proposals across aligned listening views."""
    occupied = defaultdict(list)
    for n in attacks:
        occupied[n.pitch].append(n.start)
    candidates = defaultdict(list)
    for k, b in enumerate(views):
        for j, (a, z, p, _, strength, *_) in enumerate(b["meta"]):
            if a < start or z - a < 0.085 or (strength < 0.11 and b["repair"][j] <= 0):
                continue
            if any(abs(a - t) < 0.085 for t in occupied[p]):
                continue
            candidates[int(p)].append((float(a), k, j))
    for pitch, rows in sorted(candidates.items()):
        group = []
        for t, k, j in sorted(rows):
            if group and t - group[0][0] > 0.075:
                yield pitch, [(views[b], i) for _, b, i in group]
                group = []
            if k not in [b for _, b, _ in group]:
                group.append((t, k, j))
        if group:
            yield pitch, [(views[b], i) for _, b, i in group]


class Neighbors:
    def __init__(self, notes):
        self.by_chair = defaultdict(list)
        self.notes = notes
        for j, n in enumerate(notes):
            self.by_chair[n.chair].append((j, n))
        self.start = np.array([v.start for v in notes])
        self.end = np.array([v.end for v in notes])
        self.pitch = np.array([v.pitch for v in notes])

    def alias(self, n):
        """Flag a fundamental that may be a partial of an existing tone."""
        nearby = (self.start < n.start + 0.07) & (self.end > n.start + 0.035)
        return bool(np.any(np.isin(n.pitch - self.pitch[nearby], [12, 19, 24, 28, 31, 34, 36])))

    def collision(self, n, indices):
        other = (
            (self.start < n.end - 0.045) & (self.end > n.start + 0.045) & (self.pitch == n.pitch)
        )
        other[list(indices)] = False
        return bool(np.any(other))

    def continuity(self, n, indices=()):
        """Count close transitions and independence from simultaneous voices."""
        before = after = 0.0
        occupied = 0.0
        for j, v in self.by_chair[n.chair]:
            if j in indices or v.end < n.start - 1.6 or n.end < v.start - 1.6:
                continue
            gap = max(v.start - n.end, n.start - v.end)
            overlap = max(0, min(v.end, n.end) - max(v.start, n.start))
            occupied = max(occupied, overlap / min(v.end - v.start, n.end - n.start))
            if gap >= -0.12:
                strength = np.exp(-abs(gap) / 0.38 - abs(v.pitch - n.pitch) / 12)
                if v.start < n.start:
                    before = max(before, strength)
                else:
                    after = max(after, strength)
        return float(occupied), float(before + after)


def _additions(d, notes, lane, chairs, start):
    views = d.get("views", ())
    for pitch, rows in _entries(views, notes, start):
        repairs = int(sum(b["repair"][i] > 0 for b, i in rows))
        strength = max(float(b["meta"][i, 4]) for b, i in rows)
        if not repairs and len(rows) < 2 and strength < 0.23:
            continue
        a, b = np.median([v["meta"][i, :2] for v, i in rows], axis=0)
        confidence = float(np.clip(strength, 0, 1))
        velocity = int(np.median([n.velocity for n in notes if abs(n.start - a) < 1.5] or [70]))
        options = []
        for chair in chairs:
            if not _feasible(pitch, chair):
                continue
            support = _support(rows, chair)
            n = Attack(float(a), float(b), pitch, chair, velocity, confidence, support)
            if lane.collision(n, ()):
                continue
            occ, links = lane.continuity(n)
            prior = (
                0.3 * len(rows)
                + 0.4 * repairs
                + confidence
                + 0.65 * support
                + 0.45 * links
                - 1.8 * occ
            )
            options.append(
                Edit("add", (), (n,), prior, occ, links, lane.alias(n), len(rows), repairs)
            )
        # One detector/line-based assignment before the residual is examined.
        if options:
            yield max(options, key=lambda o: o.prior)


def _section(n, j, chairs, opinions, lane):
    votes = opinions[n.source]
    if not votes:
        return
    before, links0 = lane.continuity(n, (j,))
    for chair in chairs:
        if n.chair.section == chair.section or not _feasible(n.pitch, chair) or not votes[chair]:
            continue
        alt = replace(n, chair=chair)
        occupied, links = lane.continuity(alt, (j,))
        if occupied > 0.70:
            continue
        shift = votes[chair] - votes[n.chair]
        prior = 0.23 * shift + 1.4 * (before - occupied) + 0.40 * (links - links0)
        yield Edit("part", (j,), (alt,), prior, occupied, links - links0, False, votes[chair], 0)


def _swaps(n, j, notes, opinions, lane, unique):
    nearby = np.flatnonzero(abs(lane.start - n.start) < 0.065)
    for k in nearby:
        k = int(k)
        other = notes[k]
        if (
            k <= j
            or n.chair.section == other.chair.section
            or not unique[k]
            or n.pitch == other.pitch
        ):
            continue
        if not _feasible(n.pitch, other.chair) or not _feasible(other.pitch, n.chair):
            continue
        x, y = opinions[n.source], opinions[other.source]
        votes = x[other.chair] + y[n.chair]
        if votes < 2:
            continue
        ids = (j, k)
        pair = (replace(n, chair=other.chair), replace(other, chair=n.chair))
        occ, links = zip(*(lane.continuity(a, ids) for a in pair), strict=True)
        if max(occ) > 0.70:
            continue
        links0 = sum(lane.continuity(a, ids)[1] for a in (n, other))
        motion = sum(links) - links0
        prior = 0.12 * (votes - x[n.chair] - y[other.chair]) + 0.35 * motion
        yield Edit("swap", ids, pair, prior, max(occ), motion, False, votes, 0)


def generate(score, evidence=None):
    """Propose changes to the second half; freeze same-pitch doublings."""
    d = {} if evidence is None else evidence
    notes = score.attacks
    if not notes:
        return ()
    start = float(d.get("seconds", max(n.end for n in notes))) * 0.5
    lane = Neighbors(notes)
    chairs = score.chairs
    opinions = defaultdict(Counter)
    for alternative in d.get("alternatives", ()):
        for n in alternative:
            if n.source >= 0:
                opinions[n.source][n.chair] += 1
    counts = Counter(a.source for a in notes)
    unique = [n.source < 0 or counts[n.source] == 1 for n in notes]
    result = list(_additions(d, notes, lane, chairs, start))
    for j, n in enumerate(notes):
        if not unique[j] or n.start < start or n.end - n.start < 0.06:
            continue
        observed = d.get("observed")
        support = (
            int(observed[n.source].sum())
            if observed is not None and 0 <= n.source < len(observed)
            else 0
        )
        ids = (j,)
        alias = lane.alias(n)
        if n.confidence < 0.85 or support <= 1:
            occupancy, links = lane.continuity(n, ids)
            prior = 1 - n.confidence + 0.3 * occupancy - 0.08 * links + 0.10 * alias
            result.append(Edit("drop", ids, (), prior, occupancy, links, alias, support, 0))
        if n.confidence < 0.92 or support <= 1:
            for delta in (-12, -1, 1, 12):
                p = n.pitch + delta
                if _feasible(p, n.chair):
                    alt = replace(n, pitch=p)
                    if not lane.collision(alt, ids):
                        occ, links = lane.continuity(alt, ids)
                        prior = 0.5 - n.confidence + 0.2 * links
                        result.append(
                            Edit(
                                "pitch", ids, (alt,), prior, occ, links, lane.alias(alt), support, 0
                            )
                        )
        result.extend(_section(n, j, chairs, opinions, lane))
        result.extend(_swaps(n, j, notes, opinions, lane, unique))
    return tuple(result)
