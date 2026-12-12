"""Find a small set of simultaneous instrumental lines through one melody lattice."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from orchestra.parts import PARTS
from symphony.score import Chair


def chairs(roster):
    """High to low by range midpoint. The supplied ordering carries no information."""
    roster = tuple(roster)
    if any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) for i in roster):
        raise ValueError("Chamber sections must be integer identifiers")
    count = Counter(int(i) for i in roster)
    if not count or any(i not in (*range(7), 8, 9, 10, 11, 17) for i in count):
        raise ValueError("Unsupported chamber roster")
    order = sorted(count, key=lambda i: (-(PARTS[i].low + PARTS[i].high), i))
    return tuple(Chair(i, j + 1) for i in order for j in range(count[i]))


def support(d, seats):
    names = d["names"].tolist()
    which = [
        names.index("french_horn" if a.section == 4 else a.part.name.lower().replace(" ", "_"))
        for a in seats
    ]
    table = d["votes"][:, :, which].astype(float)
    native = table[:, 0]
    shared = table.sum(axis=1) / d["observed"].sum(axis=1, keepdims=True)
    lo, hi = np.array([(a.part.low, a.part.high) for a in seats]).T
    p = d["notes"][:, 2, None]
    outside = np.maximum(lo - p, 0) + np.maximum(p - hi, 0)
    return native, shared, outside


def emission(d, seats):
    _, shared, outside = support(d, seats)
    return 0.50 * np.log(shared + 1.0e-4) - 5 * (outside > 0) - 0.35 * outside


@dataclass(frozen=True)
class PathCosts:
    cross: float = 1.8
    overlap: float = 6.0
    step: float = 0.22
    touch: float = 1.4
    colour: float = 1.8


def trace(d, score, cost=PathCosts(), width=32, *, links=None):
    """Approximate joint MAP by retaining distinct last attacks for each chair.

    Each proposal is assigned once. Penalize two overlapping phrases on one
    chair and crossings without forbidding either. A player can rest for an
    arbitrary number of other attacks. Histories with identical last attacks
    are equivalent for the next step, so keep only the best.
    """
    n, k = score.shape
    t, b, p = d["notes"].T
    if len(t) != n or np.any(np.diff(t) < 0) or not np.isfinite(score).all():
        raise ValueError("Expected ordered evidence and finite chair preferences")
    if (
        not n
        or not k
        or width < 1
        or (links is not None and (len(links) != n or not np.isfinite(links).all()))
    ):
        raise ValueError("Invalid line-search dimensions")
    if k == 1:
        return np.zeros(n, int)
    emb = d["emb"][:, 0].astype(float)
    active = np.full((1, k), -1, int)
    weight = np.zeros(1)
    steps = []
    for i in range(n):
        live = active >= 0
        since = t[i] - t[active]
        gap = t[i] - b[active]
        diff = p[i] - p[active]
        similarity = emb[active] @ emb[i]
        overlap = np.clip((-gap - 0.024) / 0.070, 0, 1)
        clash = np.maximum(overlap, np.clip((0.060 - since) / 0.035, 0, 1))
        distant = np.minimum(abs(diff), 15)
        relation = (
            cost.touch * np.exp(-abs(gap) / 0.085)
            - cost.overlap * clash
            + np.exp(-np.maximum(gap, 0) / 0.7)
            * (cost.step * (4.0 - distant) + cost.colour * (similarity - 0.72))
        )
        if links is not None:
            lag = i - active - 1
            near = live & (lag < links.shape[1])
            relation[near] += links[i, lag[near]]
        priority = np.where(live, relation, 0.0)
        # Vertical order applies only to actually sounding neighbors.
        sounding = (live & ((gap < -0.04) | (since < 0.07))).astype(float)
        above = sounding * (diff > 0)
        below = sounding * (diff < 0)
        violations = (
            np.cumsum(above, axis=1) - above + np.cumsum(below[:, ::-1], axis=1)[:, ::-1] - below
        )
        total = (weight[:, None] + priority + score[i] - cost.cross * violations).ravel()
        rank = np.argsort(-total, kind="stable")
        predecessor = []
        assigned = []
        seen = set()
        # The unassigned chairs define the state for a given new chair.
        for r in rank:
            a, j = divmod(int(r), k)
            signature = (j, *active[a, :j], *active[a, j + 1 :])
            if signature in seen:
                continue
            seen.add(signature)
            predecessor.append(a)
            assigned.append(j)
            if len(assigned) >= width:
                break
        prev, line = np.array(predecessor), np.array(assigned)
        steps.append((prev, line))
        active = active[prev]
        active[np.arange(len(line)), line] = i
        weight = total[prev * k + line]
    out = np.empty(n, int)
    idx = 0
    for i in range(n - 1, -1, -1):
        parent, j = steps[i]
        out[i] = j[idx]
        idx = parent[idx]
    return out


def balanced(score):
    """Counter an instrument that dominates the classifier on every register."""
    s = score.copy()
    for _ in range(8):
        mass = softmax(s, axis=1).mean(axis=0) * s.shape[1]
        s -= 0.35 * np.log(mass.clip(0.2, 5))
    return s
