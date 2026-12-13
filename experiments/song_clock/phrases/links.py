"""Fit several beat counts and tempo curves in each gap between landmarks."""

import itertools
from dataclasses import dataclass, replace

import numpy as np

from ..evidence import FPS
from ..ranking import lexical, phase
from .meter import evidence


@dataclass
class Option:
    count: int
    frames: np.ndarray
    score: float
    left: float
    right: float
    support: dict


def _fit(lo, hi, k, a):
    # Equally spaced integrated tempo provides a soft grid. Move intermediate
    # beats to help explain articulation, retaining physical endpoints.
    target = np.linspace(a.location[lo], a.location[hi], k + 1)
    centers = np.interp(target, a.location, np.arange(len(a.location)))
    if k == 1:
        return np.array([lo, hi])
    space = (hi - lo) / k
    width = max(2, min(22, round(space * 0.32)))
    grid = np.rint(centers[:, None] + np.arange(-width, width + 1)).astype(int)
    grid[0] = lo
    grid[-1] = hi
    grid = grid.clip(lo, hi)
    value = np.zeros(grid.shape[1])
    links = []
    for i in range(1, len(grid)):
        left = grid[i - 1][:, None]
        right = grid[i]
        mid = (left + right) // 2
        beat_score = a.quarter[right]
        off = np.maximum(
            0.62 * a.inside[mid],
            0.29 * (a.inside[(2 * left + right) // 3] + a.inside[(left + 2 * right) // 3]),
        )
        error = np.log(np.maximum(1, right - left) / max(1.0, centers[i] - centers[i - 1]))
        local = value[:, None] + off - 9 * error**2
        local[right - left < 8] = -1e8
        value = local.max(0) + beat_score
        links.append(local.argmax(0))
    j = int(value.argmax())
    selected = [hi]
    for i in range(k, 0, -1):
        j = links[i - 1][j]
        selected.append(int(grid[i - 1, j]))
    return np.array(selected[::-1])


def _grids(a, lo, hi, k, raw):
    """Include alternatives that move only one internal subdivision."""
    observed = len(raw) - 1
    if k == observed:
        yield raw
    elif k == observed - 1:
        for i in range(1, len(raw) - 1):
            yield np.delete(raw, i)
    elif k == observed + 1:
        for i, (l, r) in enumerate(itertools.pairwise(raw)):
            if r - l < 20:
                continue
            expected = (l + r) / 2
            choices = np.arange(l + 8, r - 7)
            score = a.quarter[choices] - 12 * ((choices - expected) / (r - l)) ** 2
            yield np.insert(raw, i + 1, choices[score.argmax()])
    regular = _fit(lo, hi, k, a)
    if np.min(np.diff(regular)) >= 8:
        yield regular


def _option(e, a, grid, raw_count):
    lo, hi = grid[0], grid[-1]
    k = len(grid) - 1
    q = np.arange(k + 1)
    expected = a.location[hi] - a.location[lo]
    steps = np.diff(a.location[grid])
    logdt = np.log(steps)
    onset, release, _, solo, velocity, confidence = e.rows.T
    i, j = np.searchsorted(onset, [lo / FPS - 0.04, hi / FPS - 0.04])
    weight = confidence[i:j] * np.clip((release[i:j] - onset[i:j]) / 0.46, 0.15, 1.0)
    weight *= 1 + 1.6 * solo[i:j] + 0.2 * np.clip(velocity[i:j] / 85.0, 0, 1.5)
    x = np.interp(onset[i:j] * FPS, grid, q)
    alignment = np.dot(phase(x) - 0.35, weight) / max(1.0, weight.sum())
    # Only complete sung spans can vote on a named duration inside this link.
    usable = (release[i:j] * FPS <= hi + 5) & (solo[i:j] > 0) & (release[i:j] - onset[i:j] > 0.16)
    off = np.interp(release[i:j][usable] * FPS, grid, q)
    sung = np.dot(lexical(off - x[usable]) - 0.4, weight[usable]) / max(1.0, weight[usable].sum())
    # Reward a proposed internal beat only above a floor. A silent pulse
    # can complete a bar, but does not earn credit for matching an endpoint.
    coverage = np.sum(a.quarter[grid[1:-1]] - 1.10)
    position = np.arange(lo, hi)
    fraction = np.interp(position, grid, q)
    support = e.beat[lo:hi] + 0.52 * e.down[lo:hi]
    fit = np.dot(np.cos(2 * np.pi * fraction), support) / max(2.0, support.sum())
    # A stretched note can preserve every other pulse, including the next
    # phrase's tempo. Check that the middle of this interval is unmarked.
    held = np.zeros(k, bool)
    for v in np.flatnonzero((steps > 1.42) & (steps < 2.70)):
        l, r = grid[v : v + 2]
        interior = slice(l + (r - l) // 3, r - (r - l) // 3)
        if np.max(a.quarter[interior], initial=0) < 0.85:
            held[v] = True
    steady = np.where(held, 0.0, logdt)
    anchor = float(np.median(steady))
    left = 0.55 * steady[0] + 0.45 * anchor
    right = 0.55 * steady[-1] + 0.45 * anchor
    # A supported cadence permits a stretched final beat but other gaps
    # must justify their count by independent timing evidence.
    cadence = 0.0
    if held[-1] and k == raw_count - 1:
        middle = (grid[-2] + grid[-1]) / (2 * FPS)
        crossing = (onset < middle) & (release > middle) & (confidence > 0.45)
        clear = crossing & (release < hi / FPS + 0.19)
        if np.any(clear & (solo > 0)) and clear.sum() >= 2 and clear.sum() >= 0.75 * crossing.sum():
            cadence = 0.35 * np.clip((a.strength[hi] - 1.5) / 1.6, 0, 1)
    terms = {
        "onsets": 0.80 * expected * alignment,
        "vocal_length": 0.70 * expected * sung,
        "coverage": 0.50 * coverage,
        "pulse": expected * fit,
        "tempo": -1.10 * np.sum(steady**2),
        "warp": -4.4 * np.sum(np.minimum(0.5, abs(np.diff(steady))) ** 2),
        "hold": -0.6 * held.sum(),
        "cadence": cadence,
        "baseline": -2.40 * abs(k - raw_count),
    }
    return Option(k, grid, float(sum(terms.values())), float(left), float(right), terms)


def _cadences(e, a, options):
    """Test a merged held pulse against nearby recurring accent intervals."""
    at = np.searchsorted(a.raw, a.frames)
    count = np.diff(at)
    down = evidence(e, a.raw)
    for j, k in enumerate(count):
        if k < 3:
            continue
        support = 0.0
        for gap, weight in ((1, 1.35), (2, 0.65)):
            for h in (j - gap, j + gap):
                if 0 <= h < len(count):
                    support += weight * (int(count[h] == k - 1) - int(count[h] == k))
        lo, hi = at[j : j + 2]
        contrast = min(down[lo], down[hi]) - max(down[lo + 1 : hi])
        # Return at most the ordinary one-pulse change price. The local
        # timing and release evidence must still favor a compressed count.
        vote = 2.40 * np.clip(support / 1.6, 0, 1) * np.clip(contrast / 1.8, 0, 1)
        for i, v in enumerate(options[j]):
            if v.support["cadence"] > 0.16 and vote > 0:
                terms = v.support | {"nearby_cadence": float(vote)}
                options[j][i] = replace(v, score=v.score + float(vote), support=terms)


def proposals(e, a, *, nearby=True):
    output = []
    for lo, hi in zip(a.frames[:-1], a.frames[1:], strict=True):
        expected = a.location[hi] - a.location[lo]
        raw = a.raw[(a.raw >= lo) & (a.raw <= hi)]
        low = max(1, int(np.floor(0.62 * expected)))
        high = min(16, max(low + 1, int(np.ceil(1.95 * expected))))
        counts = sorted(set(range(low, high + 1)) | {len(raw) - 1})
        options = []
        for k in counts:
            if k * 8 > hi - lo:
                continue
            rows = [_option(e, a, grid, len(raw) - 1) for grid in _grids(a, lo, hi, k, raw)]
            if rows:
                options.append(max(rows, key=lambda v: v.score))
        if not options:
            raise ValueError("No admissible interval")
        output.append(options)
    if nearby:
        _cadences(e, a, output)
    return output
