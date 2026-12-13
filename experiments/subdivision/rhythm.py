"""Estimate local straight and ternary divisions independently for simultaneous lines."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from symphony.score import PPQ


@dataclass(frozen=True)
class Pulse:
    start: int
    unit: int
    width: int
    end: int


def pulses(score):
    """Cover full denominator units, preserving the phase of a pickup."""
    for i, bar in enumerate(score.bars):
        step = min(PPQ, 4 * PPQ // bar.denominator)
        origin = bar.stop - bar.full if i == 0 and bar.short else bar.start
        # Skip entire beats before the first sounding measure. Keep
        # only a partial beat that actually intersects this bar.
        origin += ((bar.start - origin) // step) * step
        while origin < bar.stop:
            yield Pulse(max(bar.start, origin), origin, step, min(origin + step, bar.stop))
            origin += step


def sequence(cost, transition):
    """Decode a minimum-cost chain with a cost for changing the active division."""
    if (
        cost.ndim != 2
        or not cost.size
        or not np.isfinite(cost).all()
        or not 0 <= transition < np.inf
    ):
        raise ValueError("Invalid rhythm evidence")
    changes = transition * (1.0 - np.eye(cost.shape[1]))
    previous = np.zeros(cost.shape, int)
    best = cost[0]
    for i, values in enumerate(cost[1:], 1):
        choices = best[:, None] + changes
        previous[i] = choices.argmin(0)
        best = choices.min(0) + values
    result = np.empty(len(cost), int)
    result[-1] = best.argmin()
    for i in range(len(cost) - 1, 0, -1):
        result[i - 1] = previous[i, result[i]]
    return result


def density(phase, sigma, count):
    """Likelihood under a periodic onset grid with a uniform outlier component."""
    # Sum all nearby Gaussian peaks so a very fine grid tends to uniform.
    z = phase * count
    x = z - np.rint(z)
    s = sigma * count
    pdf = sum(np.exp(-0.5 * ((x - k) / s) ** 2) for k in (-2, -1, 0, 1, 2))
    return np.log(0.16 + 0.84 * pdf / (np.sqrt(2 * np.pi) * s))


def emissions(widths, index, phase, sigma, weight):
    """Each pulse selects straight timing, triplets or two sets of triplets.

    Straight timing is a mixture over common regular grids. A fine division
    has more opportunities but less probability within each narrow peak.
    """

    def total(n):
        return np.bincount(index, weight * density(phase, sigma, n), minlength=len(widths))

    costs = []
    for n, prior in [(1, 0.2), (2, 0.4), (4, 0.3), (8, 0.1)]:
        costs.append(np.where(widths >= 3 * n, np.log(prior) + total(n), -np.inf))
    norm = sum(
        np.where(widths >= 3 * n, p, 0.0) for n, p in [(1, 0.2), (2, 0.4), (4, 0.3), (8, 0.1)]
    )
    normal = logsumexp(costs, axis=0) - np.log(norm)
    cost = np.column_stack(
        [np.zeros(len(widths)), normal - total(3) + 0.42, normal - total(6) + 0.87]
    )
    cost[widths % 3 != 0, 1] = 1.0e3
    cost[(widths % 6 != 0) | (widths < 12), 2] = 1.0e3
    return cost


def infer(score, *, pooled=False, transition=1.65):
    """Return one candidate grid per note and a count of the chosen pulse types."""
    cells = list(pulses(score))
    edges = np.array([p.start for p in cells] + [cells[-1].end])
    widths = np.array([p.width for p in cells])
    origins = np.array([p.unit for p in cells])
    all_seconds = score.time(edges)
    rows = defaultdict(list)
    for i, (_, a) in enumerate(score.rows()):
        rows[None if pooled else a.chair].append(i)
    time = np.array([a.start for _, a in score.rows()])
    ticks, seconds = np.array(score.clock).T
    pos = np.interp(time, seconds, ticks)
    # Tolerate a slightly early downbeat without handing it to the last run.
    unit_index = np.searchsorted(edges[1:], pos, side="right").clip(0, len(cells) - 1)
    index = np.searchsorted(edges[1:], pos + 0.09 * widths[unit_index], side="right").clip(
        0, len(cells) - 1
    )
    phase = (pos - origins[index]) / widths[index]
    sigma = np.clip(0.034 / np.diff(all_seconds)[index], 0.035, 0.09)
    hop = np.zeros(len(time), int)
    support = np.zeros((len(rows), 3), int)
    for j, ids in enumerate(rows.values()):
        ids = np.asarray(ids)
        ix = index[ids]
        # Multiple pitches played together are evidence for a single subdivision.
        t = np.sort(time[ids])
        nearby = np.searchsorted(t, time[ids] + 0.034) - np.searchsorted(t, time[ids] - 0.034)
        cost = emissions(widths, ix, phase[ids], sigma[ids], 1 / nearby)
        # Disallow partial pulses, including clipped pickup ends.
        cost[np.diff(edges) != widths, 1:] = 1.0e3
        path = sequence(cost, transition)
        support[j] = np.bincount(path, minlength=3)
        hop[ids] = np.where(path[ix] > 0, widths[ix] // np.array([1, 3, 6])[path[ix]], 0)
    return (
        hop,
        origins[index],
        pos,
        dict(zip(("straight", "thirds", "sixths"), support.sum(0).tolist(), strict=True)),
    )
