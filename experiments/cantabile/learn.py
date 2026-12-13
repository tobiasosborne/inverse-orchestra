"""Estimate broad source-filter surfaces and movement statistics across performers."""

import json
from collections import Counter

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .voice import (
    CYCLE,
    DYNAMICS,
    GRID,
    LIMIT,
    PARTIALS,
    VERSION,
    VOWELS,
    hz,
    norm_db,
    prior,
    source_db,
)

DYNAMIC = {"pp": 0, "slow_piano": 0, "slow_forte": 2, "forte": 2}
FBASE = 42.0
RESOLUTION = 48
AXIS = np.arange(402)


def collapse(rows):
    """Aggregate normalized levels at each harmonic, weighting each exercise as a unit."""
    shape = (2, 5, 3, len(GRID), PARTIALS)
    values = np.zeros(shape)
    counts = np.zeros(shape)
    balance = Counter((r["singer"], r["vowel"], DYNAMIC.get(r["style"], 1)) for r, _ in rows)
    for r, data in rows:
        if not data.usable:
            continue
        n = 0 if r["role"] in ("S", "A") else 1
        v = VOWELS.index(r["vowel"])
        d = DYNAMIC.get(r["style"], 1)
        w = 1 / (balance[r["singer"], r["vowel"], d] * len(data.pitch))
        qi = np.clip(np.rint(2 * (data.pitch - GRID[0])).astype(int), 0, len(GRID) - 1)
        valid = hz(data.pitch)[:, None] * CYCLE < LIMIT
        # A soft floor reduces the influence of occasional spectral nulls.
        db = np.maximum(data.db, -60.0)
        np.add.at(values[n, v, d], qi, w * db * valid)
        np.add.at(counts[n, v, d], qi, w * valid)
    return values, counts


def smooth(z, span):
    return gaussian_filter1d(z, span, axis=-2, mode="constant")


def transfer(values, counts, dynamic):
    """Pool resonances at a common acoustic frequency as the fundamental moves."""
    f = hz(GRID)[:, None] * CYCLE
    ix = np.clip(np.rint(np.log2(f / FBASE) * RESOLUTION).astype(int), 0, len(AXIS) - 1)
    pitch = np.arange(len(GRID))[:, None]
    source = source_db(dynamic)
    residual = values - source * counts

    def aggregate(x):
        table = np.zeros((len(GRID), len(AXIS)))
        np.add.at(table, (pitch, ix), x)
        return table

    def blurred(x):
        return gaussian_filter1d(smooth(x, 10), 3.6, axis=-1, mode="nearest")

    den = blurred(aggregate(counts))
    num = blurred(aggregate(residual))
    local = num / den.clip(min=1e-12)
    total = num.sum(axis=0) / den.sum(axis=0).clip(min=1e-12)
    support = den / (den + 0.00025)
    table = local * support + total * (1 - support)
    return table[pitch, ix] + source


def fit_timbre(rows, *, width=3.0, blend=0.62):
    val, cnt = collapse(rows)
    slopes = np.array([[1, 0.23, 0.015], [0.22, 1, 0.22], [0.015, 0.23, 1]])
    means = np.einsum("uv,gavph->gauph", slopes, val)
    counts = np.einsum("uv,gavph->gauph", slopes, cnt)
    body = np.empty_like(means)
    for group in range(2):
        fallback = norm_db(prior(group))
        for v in range(len(VOWELS)):
            for d, velocity in enumerate(DYNAMICS):
                x = means[group, v, d]
                w = counts[group, v, d]
                tract = transfer(x, w, velocity)
                support = smooth(w, width)
                direct = smooth(x, width) / support.clip(min=1e-9)
                mixing = blend * support / (support + 0.002)
                combined = (1 - mixing) * tract + mixing * direct
                coverage = smooth(w, 16)
                keep = coverage / (coverage + 0.0004)
                value = combined * keep + fallback[v, d] * (1 - keep)
                mask = hz(GRID)[:, None] * CYCLE < LIMIT
                body[group, v, d] = norm_db(np.where(mask, value, -75))
    return body


def weighted_median(values, weights):
    order = np.argsort(values)
    w = weights[order]
    return np.interp(0.5 * w.sum(), np.cumsum(w) - 0.5 * w, values[order])


def fit_motion(rows):
    """Pool within a performer before computing regional medians."""
    result = np.empty((2, 3, len(GRID), 3))
    for group in range(2):
        samples = []
        names = []
        for r, obs in rows:
            if r["exercise"] != "long_tones" or r["style"] == "straight":
                continue
            if (r["role"] in ("S", "A")) != (group == 0):
                continue
            for pitch, depth, rate, delay in obs.motion:
                if not (12 <= depth <= 135 and 4 <= rate <= 7.5 and np.isfinite(delay)):
                    continue
                samples.append((pitch, DYNAMIC.get(r["style"], 1), rate, depth, delay))
                names.append(r["singer"])
        table = np.array(samples)
        singers = Counter(names)
        balance = np.array([1 / singers[k] for k in names])
        for i in range(3):
            for j, q in enumerate(GRID):
                weights = (
                    np.exp(-0.5 * ((table[:, 0] - q) / 6) ** 2 - 0.75 * (table[:, 1] - i) ** 2)
                    * balance
                )
                result[group, i, j] = [weighted_median(col, weights) for col in table[:, 2:].T]
    return result.clip([4.5, 30, 0.09], [6.8, 93, 0.42])


def fit(rows, output, settings=None):
    settings = settings or {}
    body = fit_timbre(rows, **settings)
    motion = fit_motion(rows)
    ranges = {}
    for group in ("SA", "TB"):
        pitch = np.concatenate([x.pitch for r, x in rows if r["role"] in group])
        ranges[group] = np.round(np.percentile(pitch, [1, 5, 50, 95, 99]), 2).tolist()
    meta = {
        "version": VERSION,
        "clips": len(rows),
        "singers": len({r["singer"] for r, _ in rows}),
        "percentiles": ranges,
        "settings": settings,
    }
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            body=body.astype(np.float16),
            motion=motion.astype(np.float32),
            metadata=json.dumps(meta, sort_keys=True),
        )
    return meta
