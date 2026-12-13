"""Reconcile local counting disagreements between two acoustically matched performances."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from experiments.conductor import Clock
from experiments.conductor.clock import interpolate


@dataclass(frozen=True)
class Plateau:
    start: int
    end: int
    difference: int


def stable_spans(warp, a, b, width):
    """Regions of shared bar phase, separated by a persistent change in the count."""
    pa, pb = a.position(warp.left), b.position(warp.right)
    diff = (pa - pb) / width
    residual = median_filter(diff, size=31, mode="nearest")
    label = np.rint(residual).astype(int)
    support = gaussian_filter1d((np.abs(diff - label) < 0.10).astype(float), 18)
    good = (np.abs(residual - label) < 0.09) & (support > 0.64)
    changes = np.flatnonzero((label[1:] != label[:-1]) | (good[1:] != good[:-1])) + 1
    edges = np.r_[0, changes, len(label)]
    result = []
    for i, j in itertools.pairwise(edges):
        if not good[i] or min(pa[j - 1] - pa[i], pb[j - 1] - pb[i]) < 2.8 * width:
            continue
        if result and result[-1].difference == label[i]:
            result[-1] = Plateau(result[-1].start, int(j), int(label[i]))
        else:
            result.append(Plateau(int(i), int(j), int(label[i])))
    return result


def continuity(clock, lo, hi):
    """How much did this clock's local pulse duration depart from surrounding tempi?"""
    n, d = clock.meters[0]
    unit = 4 / d
    grid = np.arange(clock.pickup, clock.bars[-1] + 1.0e-6, unit)
    t = clock.time(grid)
    mid = 0.5 * (t[1:] + t[:-1])
    inside = (mid >= lo) & (mid < hi)
    step = np.log(np.diff(t))
    prior = step[mid < lo][-8 * n :]
    after = step[mid >= hi][: 8 * n]
    if not len(prior) or not len(after) or not inside.any():
        return None
    centre = np.interp(mid[inside], [lo, hi], [np.median(prior), np.median(after)])
    trajectory = step[inside]
    deviations = np.minimum(0.75, abs(trajectory - centre))
    roughness = np.minimum(0.75, np.abs(np.diff(np.r_[centre[0], trajectory, centre[-1]])))
    return float(np.mean(deviations**2) ** 0.5 + 0.35 * np.mean(roughness))


def disagreements(warp, left, right):
    """Retain the original clocks when there is no evidence for a shared time axis."""
    summary = warp.summary()
    report = {"alignment": summary, "disputes": []}
    meters = {*left.meters, *right.meters}
    if len(meters) != 1 or left.pickup != right.pickup:
        return report | {"abstained": "incompatible meters or openings"}
    if summary["gain"] < 0.14 or summary["mean_similarity"] < 0.55:
        return report | {"abstained": "weak spectral relation"}
    numerator, denominator = next(iter(meters))
    width = 4 * numerator / denominator
    spans = stable_spans(warp, left, right, width)
    report["plateaus"] = [
        {
            "seconds": [float(warp.left[p.start]), float(warp.left[p.end - 1])],
            "difference_bars": p.difference,
        }
        for p in spans
    ]
    if not spans or spans[0].difference or spans[0].start > len(warp.left) * 0.15:
        return report | {"abstained": "no stable common opening"}
    for x, y in itertools.pairwise(spans):
        # Give each transfer a little context *inside* the adjacent matches.
        lo = max((x.start + x.end) // 2, x.end - 35)
        hi = min((y.start + y.end) // 2, y.start + 35)
        first = continuity(left, warp.left[lo], warp.left[hi])
        second = continuity(right, warp.right[lo], warp.right[hi])
        gain = warp.similarity[lo:hi] - warp.offset_baseline[lo:hi]
        choice = None
        if (
            first is not None
            and second is not None
            and np.mean(gain) > 0.08
            and abs(first - second) > 0.05
            and max(first, second) > 0.11
        ):
            choice = "left" if first < second else "right"
        report["disputes"].append(
            {
                "left_cost": first,
                "right_cost": second,
                "first": lo,
                "last": hi,
                "count": y.difference - x.difference,
                "trust": choice,
                "local_gain": float(np.mean(gain)),
                "seconds": [float(warp.left[lo]), float(warp.left[hi])],
            }
        )
    return report


def transfer(warp, clock):
    """Transport a complete clock through a match, with local tempo extrapolation at the edges."""
    times = interpolate(clock.times, warp.left, warp.right)
    return Clock(
        times, clock.quarters, clock.bars, clock.meters, clock.pickup, source="other-performance"
    )


def _local(target, peer, warp, intervals):
    if not intervals:
        return target
    width = 4 * target.meters[0][0] / target.meters[0][1]
    knots = target.times.copy()
    for lo, hi, _ in intervals:
        if lo < target.times[0] or hi > target.times[-1] or hi <= lo:
            raise ValueError("An edit exceeds clock bounds")
        anchor = peer.times
        y = interpolate(anchor, warp.right, warp.left)
        knots = np.r_[knots, lo, hi, y[(y > lo) & (y < hi)]]
    knots = np.sort(knots)
    knots = knots[np.r_[True, np.diff(knots) > 1.0e-6]]
    knots[-1] = target.times[-1]
    new = target.position(knots)
    total = 0
    for lo, hi, added in intervals:
        q0, q1 = target.position(np.array([lo, hi]))
        target_duration = q1 - q0 + added * width
        if target_duration <= 0:
            raise ValueError("Inconsistent performance traversal")
        selected = (knots >= lo) & (knots < hi)
        p0, p1 = peer.position(warp.map([lo, hi]))
        pro = peer.position(warp.map(knots[selected]))
        # Normalize at both ends so the correction is continuous and exact.
        new[selected] = q0 + total * width + (pro - p0) * target_duration / (p1 - p0)
        new[knots >= hi] += added * width
        total += added
    count = len(target.meters) + total
    if count <= int(bool(target.pickup)) or np.any(np.diff(new) <= 0):
        raise ValueError("Nonmonotone synchronized piece")
    bars = np.arange(count + 1, dtype=float) * width
    if target.pickup:
        bars[1:] += target.pickup - width
    if abs(bars[-1] - new[-1]) > 1.0e-5:
        raise ValueError("Broken final coordinate")
    new[-1] = bars[-1]
    return Clock(
        knots, new, bars, (target.meters[0],) * count, target.pickup, source="shared-count"
    )


def reconcile(warp, a, b, *, minimum_bars=1):
    if type(minimum_bars) is not int or minimum_bars < 1:
        raise ValueError("Require one or more bars of disagreement")
    report = disagreements(warp, a, b)
    report["minimum_bars"] = minimum_bars
    left, right = [], []
    for item in report["disputes"]:
        i, j, k = item["first"], item["last"], item["count"]
        if abs(k) < minimum_bars:
            item["deferred"] = "below threshold"
            continue
        if not (
            a.times[0] <= warp.left[i] < warp.left[j] <= a.times[-1]
            and b.times[0] <= warp.right[i] < warp.right[j] <= b.times[-1]
        ):
            item["deferred"] = "outside the common span"
            continue
        if item["trust"] == "left":
            right.append((warp.right[i], warp.right[j], k))
        elif item["trust"] == "right":
            left.append((warp.left[i], warp.left[j], -k))
    return _local(a, b, warp, left), _local(b, a, warp.inverse(), right), report
