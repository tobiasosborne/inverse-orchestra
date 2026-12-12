"""Competing tempo and bar paths. A bar owns a variable number of pulses.
Every comparison uses the proposed written locations of the active notes.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.special import expit

from orchestra.pulse import Grid, Q


def cue(d, g):
    # Evidence at each pulse for a metrical accent. Saturate doublings.
    times = g.times
    x = np.arange(len(times))
    notes = d["base"]
    t = np.array([v.start for v in notes])
    pos = np.interp(t, times, x)
    near = np.rint(pos).astype(int)
    z = np.exp(-0.5 * ((t - times[near]) / 0.082) ** 2)

    def density(w):
        return np.log1p(np.bincount(near, weights=w * z, minlength=len(times)))

    lows = density(np.array([v.pitch <= 52 for v in notes]))
    strong = density(np.array([v.confidence for v in notes]))
    held = density(np.array([min(1.7, (v.end - v.start) ** 0.6) for v in notes]))
    index = np.rint(times * 50).astype(int).clip(0, d["beat"].shape[1] - 1)
    prob = maximum_filter1d(expit(d["beat"][1] + 0.15), 7)[index]
    sal = 1.8 * prob + 0.60 * lows + 0.48 * strong + 0.36 * held
    return sal - gaussian_filter1d(sal, 5), prob


def transfer(g, times, pulses, unit=4):
    # Maintain triplet locations when the pulse path is unchanged.
    offset = round(np.interp(g.times[0], times, np.arange(len(times))))
    removed = round(np.interp(times[0], g.times, np.arange(len(g.times))))
    triplets = {
        i + offset - removed for i in g.tuplets if 0 <= i + offset - removed < len(times) - 1
    }
    return Grid(times, np.array(pulses, dtype=int) * Q, triplets, unit)


def refine(d, g):
    """Update shared rubato by pooling chord attacks close to a pulse."""
    events = d["base"]
    t = np.array([n.start for n in events])
    w = np.array([n.confidence for n in events])
    i = np.rint(g.tick(t) / Q).astype(int)
    dt = t - g.times[i]
    w *= np.exp(-0.5 * (dt / 0.062) ** 2)
    shift = np.bincount(i, w * dt, minlength=len(g.times)) / (
        np.bincount(i, w, minlength=len(g.times)) + 0.73
    )
    residual = shift * 0.81 + 0.19 * gaussian_filter1d(shift, 1.1)
    updated = g.times + residual.clip(-0.049, 0.049)
    return Grid(updated, g.bars.copy(), g.tuplets.copy(), g.unit)


def parse(d, g, penalty, duple_bias):
    """Max-product segmentation with a persistence cost and flexible phase."""
    sal, prob = cue(d, g)
    n = len(sal) - 1
    meters = [2, 3, 4]
    cost = np.full((n + 5, 3), np.inf)
    prev = np.full((n + 5, 3), -1, int)
    for i in range(n):
        for k, m in enumerate(meters):
            # A pick-up is represented by leading rests in a complete bar.
            if i < m and cost[i, k] > 0.30 * i:
                cost[i, k] = 0.30 * i
            if not np.isfinite(cost[i, k]):
                continue
            local = sal[i] - 0.24 - 0.28 * (prob[i + 1 : i + m] - 0.35).sum()
            # Pattern repetition one bar back.
            if i >= m:
                local += 0.18 * np.clip(sal[i - m] * sal[i], -1, 2)
            period = np.median(np.diff(g.times[max(0, i - 3) : i + m + 3]))
            if m == 2:
                local += duple_bias + 0.29 * np.tanh((period - 0.46) / 0.18)
            if m == 3:
                local -= 0.035
            for j in range(3):
                val = cost[i, k] - local + penalty * (j != k)
                if val < cost[i + m, j]:
                    cost[i + m, j], prev[i + m, j] = val, k
    i, k = np.unravel_index((cost[n : n + 4] + np.arange(4)[:, None] * 0.16).argmin(), (4, 3))
    i += n
    path = [i]
    while i >= 0 and prev[i, k] >= 0:
        k = prev[i, k]
        i -= meters[k]
        path.append(i)
    path = path[::-1]
    if len(path) < 2:
        return g
    if path[0] > 0:
        path.insert(0, path[0] - (path[1] - path[0]))
    lo, hi = path[0], path[-1]
    times = np.r_[
        g.times[0] + np.arange(lo, 0) * (g.times[1] - g.times[0]),
        g.times,
        g.times[-1] + np.arange(1, hi - n + 1) * (g.times[-1] - g.times[-2]),
    ]
    return transfer(g, times, np.asarray(path) - lo)


def cost(d, g):
    sal, db = cue(d, g)
    b = g.bars[:-1] // Q
    meters = np.diff(g.bars) // Q
    # Compare accent density with the rest of the passage and penalize
    # gratuitous meter changes. A held strong bass entrance is informative.
    length = np.diff(g.times[g.bars // Q])
    prior = 0.16 * np.log(length / 1.82) ** 2
    # Strong and weak accents can be interchangeable in a binary passage.
    # Require evidence before abandoning the audio tracker's barlines.
    initial = d["initial"]
    ref = initial.times[initial.bars[:-1] // Q]
    alt = g.times[b]
    near = np.searchsorted(ref, alt).clip(0, len(ref) - 1)
    agree = np.minimum(abs(ref[near] - alt), abs(ref[(near - 1).clip(0)] - alt)) < 0.075
    disagreement = len(ref) + len(alt) - 2 * agree.sum()
    return float(
        0.36 * disagreement
        + np.sum(prior + 0.25 - sal[b] - 0.19 * (db[b] - 0.42) + 0.08 * (meters == 2))
        + 2.6 * np.count_nonzero(np.diff(meters))
    )


def paths(d):
    initial = d["initial"]
    tuned = refine(d, initial)
    options = [
        ("pulse", initial),
        ("rubato", tuned),
        ("accents", parse(d, tuned, 4.2, -0.18)),
        ("duple", parse(d, tuned, 5.1, 0.20)),
    ]
    unique = []
    for name, g in options:
        if not any(
            np.array_equal(g.bars, z.bars) and np.array_equal(g.times, z.times) for _, z in unique
        ):
            unique.append((name, g))
    return unique
