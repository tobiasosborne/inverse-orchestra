"""Learn local rhythmic values without changing the chosen musical time scale."""

import numpy as np
from scipy.ndimage import maximum_filter1d

from .events import extract

# Measured in 24ths of a quarter. Sixteenth triplets and thirty-seconds
# both fit. A beat has one vocabulary so no two note values conflict.
STRAIGHT = np.arange(0, 24, 3)
TERNARY = np.arange(0, 24, 4)
VALUES = np.array([3, 4, 6, 8, 9, 12, 16, 18, 21, 24, 30, 36, 42, 48, 60, 72, 84, 96, 120, 144])


def vocabulary(path):
    total = round(path.length * 24)
    allowed = STRAIGHT if path.bar % 1 else np.union1d(STRAIGHT, TERNARY)
    return np.r_[np.arange(total)[np.isin(np.arange(total) % 24, allowed)], total]


def phase_features(t, bar):
    return [
        t % 24,
        t % 12 == 0,
        t % 6 == 0,
        t % 24 == 0,
        t % 3 == 0,
        t % 8 == 0,
        t % bar == 0,
        t % bar / bar,
    ]


def pulse_features(d, time):
    z = maximum_filter1d(d["beat"].astype(float), 3, axis=1)
    k = np.rint(time * 50).astype(int).clip(0, z.shape[1] - 1)
    return z[:, k].T


def onset_examples(d, path):
    idx, a, b, p, _prob = extract(d)
    grid = vocabulary(path)[:-1]
    times = path.time(grid / 24)
    q = path.position(a) * 24
    period = (path.times[-1] - path.times[0]) / path.length
    qoff = path.position(b) * 24
    displacement = grid - q[:, None]
    i, j = np.nonzero(abs(displacement) <= 7.1)
    g = grid[j]
    err = q[i] - g
    dt = a[i] - times[j]
    span = qoff[i] - g
    fields = [
        period + np.zeros(len(i)),
        err,
        abs(err),
        dt,
        abs(dt),
        span,
        b[i] - a[i],
        *phase_features(g, round(path.bar * 24)),
        pulse_features(d, times[j]),
        d["meta"][idx[i], 4],
        d["repair"][idx[i]],
        p[i],
    ]
    # Relative timing of the next and preceding accompaniment can disambiguate
    # a late beat from an intentional offbeat.
    same = a[:, None] - times
    for tolerance in (0.025, 0.055, 0.10):
        weights = np.exp(-0.5 * (same / tolerance) ** 2)
        fields.append(weights.sum(axis=0)[j] - weights[i, j])
        fields.append((weights * (p[:, None] < 55)).sum(axis=0)[j])
    for unit in (3, 4, 6, 8, 12, 24):
        fields.append(abs(span / unit - np.rint(span / unit)))
    neighboring = times[j, None] - a[None, :]
    close = (abs(p[i, None] - p[None, :]) < 6) & (i[:, None] != np.arange(len(a)))
    for sign in (-1, 1):
        gap = sign * neighboring
        best = np.min(np.where((gap > 0.04) & close, gap, 9), axis=1)
        fields.extend([best, best / period])
    within = abs(np.floor(q[:, None] / 24) - np.floor(g / 24)) < 1.1
    for div in (2, 3, 4, 6, 8):
        delta = q * div / 24
        fields.append((abs(delta - np.rint(delta)) @ within) / np.maximum(1, within.sum(axis=0)))
    return np.column_stack(fields), i, j, grid


def marked_grid(path, raw):
    t = np.arange(round(path.length * 24) + 1)
    trip = set(np.floor_divide(raw[raw % 3 != 0], 24).astype(int).tolist())
    groups = np.isin(t // 24, list(trip))
    return t[np.where(groups, t % 4 == 0, t % 3 == 0)], trip


def predict_onsets(model, d, path):
    features, i, j, grid = onset_examples(d, path)
    prob = model.predict_proba(features)[:, 1]
    values = np.full((i.max() + 1, len(grid)), -1.0)
    values[i, j] = prob
    first = grid[values.argmax(axis=1)]
    # Compare joint support of straight and tuplet readings beat by beat.
    use = first.copy()
    for b in np.unique(first[first % 3 != 0] // 24):
        group = (first // 24 == b) & (first % 12 != 0)
        where = np.flatnonzero(group)
        fit = values[where]
        straight = grid % 3 == 0
        triple = grid % 4 == 0
        score = fit[:, triple].max(axis=1).sum() - fit[:, straight].max(axis=1).sum()
        compatible = triple if score > 0.18 else straight
        use[where] = grid[compatible][fit[:, compatible].argmax(axis=1)]
    slots, triplets = marked_grid(path, use)
    # If two interpretations disagreed exactly at a boundary, snap again
    # with all legal starting positions fixed.
    valid = np.isin(grid, slots)
    order = np.argmax(values[:, valid], axis=1)
    result = grid[valid][order]
    return result, slots, triplets


def release_examples(d, path, i, x, following, grid):
    idx, a, b, p, _prob = extract(d)
    period = (path.times[-1] - path.times[0]) / path.length
    span = x[:, None] + VALUES
    # Include the next attack even when its interval is a syncopation.
    span = np.column_stack([span, np.where(np.isin(following - x, VALUES), -1, following)])
    mask = np.isin(span, grid) & (span <= following[:, None]) & (span > x[:, None])
    row, col = np.nonzero(mask)
    t = span[row, col]
    which = i[row]
    start = x[row]
    length = t - start
    end = path.time(t / 24)
    behind = path.time(following[row] / 24) - b[which]
    left = following[row] - t
    dt = end - b[which]
    bar = round(path.bar * 24)
    attacks = path.position(a) * 24
    frelease = path.position(b) * 24
    next_same = abs(attacks[None, :] - t[:, None])
    z = [
        np.full(len(row), period),
        length,
        length % 24,
        length % 12,
        left,
        left % 12,
        left == 0,
        behind,
        behind / period,
        dt,
        abs(dt),
        dt / period,
        abs(dt) / period,
        (b[which] - a[which]) / np.maximum(0.01, end - a[which]),
        (end - a[which]),
        d["repair"][idx[which]],
        d["meta"][idx[which], 4],
        p[which],
        *phase_features(t, bar),
        *phase_features(start, bar),
        pulse_features(d, end),
        (start // bar != (t - 1) // bar),
        np.sum(next_same < 2, axis=1),
        np.sum(abs(frelease[None, :] - t[:, None]) < 2, axis=1),
    ]
    return np.column_stack(z), row, t


def finalize(model, d, path, lines, grid):
    index = {row: i for i, row in enumerate(extract(d)[0])}
    sequence = []
    for line in lines:
        for i, n in enumerate(line):
            end = line[i + 1].x * 2 if i + 1 < len(line) else path.length * 24
            sequence.append((index[n.row], round(n.x * 2), round(end), n))
    i, x, following = np.asarray([v[:3] for v in sequence]).T
    values, row, end = release_examples(d, path, i, x, following, grid)
    prob = model.predict_proba(values)[:, 1]
    for j, item in enumerate(sequence):
        which = np.flatnonzero(row == j)
        if len(which):
            item[-1].y = end[which[np.argmax(prob[which])]] / 2
