"""Infer individual string voices and written notes on a candidate clock."""

import numpy as np

from orchestra.chorale_parts import CATALOG
from orchestra.evidence import Event
from orchestra.notation import Chord, Score
from orchestra.pulse import Grid, Q
from strings.audio import Tone
from strings.players import FAMILIES, key_fit, label_ids, track

from .clock import attacks

FAMILY = (0, 0, 1, 2)
IDS = label_ids(FAMILY)


def extract(d):
    idx = attacks(d)
    m = d["meta"]
    prob = d["prob"][:, [list(d["instruments"]).index(k.lower()) for k in FAMILIES]]
    return idx, m[idx, 0].astype(float), m[idx, 1].astype(float), m[idx, 2].astype(int), prob


def staff_features(d):
    """Describe pitch order over each note's life, independent of the written clock."""
    idx, a, b, p, prob = extract(d)
    n = len(p)
    dp = p[None, :] - p[:, None]
    dt = a[None, :] - a[:, None]
    length = b - a
    whole = np.quantile(p, [0.10, 0.25, 0.5, 0.75, 0.9])
    z = [
        p,
        p[:, None] - whole,
        length,
        d["repair"][idx],
        prob[idx],
        d["meta"][idx, 3:],
        d["shape"][idx],
    ]
    above = dp > 0
    below = dp < 0
    for fraction in (0.0, 0.24, 0.56, 0.84):
        t = a + fraction * length
        active = (a <= t[:, None] + 0.034) & (b > t[:, None] + 0.012)
        for mask in (above, below):
            which = active & mask
            z.extend(
                [
                    which.sum(1),
                    np.min(np.where(which, abs(dp), 36), axis=1),
                    np.max(np.where(which, abs(dp), 0), axis=1),
                ]
            )
    for width in (0.065, 0.45, 1.8, 5.0):
        active = abs(dt) < width
        z.extend(
            [
                np.sum(active & above, axis=1),
                np.sum(active & below, axis=1),
                np.mean(active, axis=1),
                np.sum(active * dp, axis=1) / active.sum(1),
            ]
        )
    for delta in (a[:, None] - b[None, :], a[None, :] - b[:, None]):
        for mask in (dp == 0, above, below):
            z.append(np.min(np.where(mask, abs(delta), 9), axis=1))
    for scale in (0.09, 0.35):
        match = (abs(dt) < scale) & (abs(b - b[:, None]) < scale) & (~np.eye(n, dtype=bool))
        z.extend([np.sum(match & above, axis=1), np.sum(match & below, axis=1)])
    return np.column_stack(z)


def slots(position, period, total, bar):
    """Choose one rhythmic vocabulary per written beat and share across players."""
    end = round(total * Q)
    grid = [0.0]
    triplets = set()
    for i in range(0, end, Q):
        values = position[(position >= i / Q - 0.025) & (position < (i + Q) / Q - 0.025)] - i / Q
        values = values[(values > 0.06) & (values < 0.94)]
        step = 3.0
        if len(values) >= 2:

            def error(d, values=values):
                return np.abs(values - np.round(values * d) / d)

            straight = error(4)
            ternary = error(3)
            if (
                bar % 1 == 0
                and i + Q <= end
                and np.mean(straight - ternary) > 0.032
                and (ternary < 0.063).sum() >= 2
            ):
                step = 4.0
                triplets.add(i // Q)
            elif period > 0.61 and len(values) >= 3 and np.mean(straight - error(8)) > 0.028:
                step = 1.5
        grid.extend(np.arange(i + step, min(end, i + Q) + 0.001, step))
    return np.array(grid), triplets


def snap(path, a, b, p):
    period = (path.times[-1] - path.times[0]) / path.length
    pos = path.position(a)
    boundaries, triplets = slots(pos, period, path.length, path.bar)
    times = path.time(boundaries / Q)
    edge = np.select(
        [boundaries % 12 == 0, boundaries % 6 == 0, boundaries % 3 == 0, boundaries % 4 == 0],
        [0, 0.24, 0.64, 0.6],
        default=1.25,
    )
    # A chord should pay once for its written subdivision.
    window = np.clip(0.14 * period, 0.035, 0.075)
    shared = np.exp(-0.5 * ((a - a[:, None]) / window) ** 2)
    shared *= (p[:, None] != p) | np.eye(len(p), dtype=bool)
    center = 0.33 * a + 0.67 * ((shared @ a) / shared.sum(axis=1))
    tolerance = np.clip(period * 0.089, 0.034, 0.063)
    cost = ((center[:, None] - times[:-1]) / tolerance) ** 2 + edge[:-1]
    ix = cost.argmin(axis=1)
    x = boundaries[ix]
    target = (b + 0.024)[:, None]
    err = (target - times) / np.clip(0.19 * period, 0.064, 0.17)
    odd = (boundaries - x[:, None]) % 6 != 0
    yc = err**2 + 1.25 * edge + 0.7 * odd
    yc[boundaries <= x[:, None]] = np.inf
    y = boundaries[yc.argmin(axis=1)]
    return x, y, boundaries, triplets


def estimate(d, path, staff, values=None, links=None, weight=1.0):
    idx, a, b, p, prob = extract(d)
    if values is None:
        x, y, grid, triplets = snap(path, a, b, p)
    else:
        from .rhythm import finalize, predict_onsets

        start, slots, triplets = predict_onsets(values[0], d, path)
        x, grid = start / 2, slots / 2
        t = path.time(grid / Q)
        error = np.abs(t - (b + 0.023)[:, None])
        error += 0.024 * ((grid[None, :] - x[:, None]) % 6 != 0)
        error[grid[None, :] <= x[:, None]] = np.inf
        y = grid[error.argmin(axis=1)]
    # At most four single-player lines. Retain the strongest pitch at a
    # duplicate attack unless the waveform supplies independently timed peaks.
    keep = []
    for t in np.unique(x):
        batch = np.flatnonzero(x == t)
        used = []
        for j in sorted(
            batch,
            key=lambda j: (
                -(d["repair"][idx[j]] + 0.4 * d["meta"][idx[j], 4] + 0.08 * (b[j] - a[j]))
            ),
        ):
            if len(used) == 4:
                break
            if any(p[k] == p[j] and abs(a[k] - a[j]) < 0.09 for k in used):
                continue
            used.append(j)
        keep.extend(sorted(used, key=lambda k: -p[k]))
    notes = [
        Tone(
            int(idx[i]),
            a[i],
            b[i],
            int(p[i]),
            float(d["repair"][idx[i]]),
            float(d["meta"][idx[i], 4]),
            x[i],
            y[i],
        )
        for i in keep
    ]
    extra = -1.85 * np.log(staff[keep] + 0.02) if staff is not None else None
    if links is None:
        allocation = track(notes, FAMILY, prob, [None] * 4, limit=48, acoustic_cost=extra)
    else:
        from .links import voices

        allocation = voices(notes, staff[keep], links[np.ix_(keep, keep)], weight=weight)
    parts = [[n for j, n in enumerate(notes) if allocation.get(j) == which] for which in range(4)]
    period = (path.times[-1] - path.times[0]) / path.length
    for line in parts:
        for i, n in enumerate(line):
            following = line[i + 1] if i + 1 < len(line) else None
            if following and (n.y >= following.x or following.a - n.b < min(0.39 * period, 0.21)):
                n.y = following.x
            if n.y <= n.x:
                raise ValueError("Nonpositive duration")
    if values is not None and values[1] is not None:
        finalize(values[1], d, path, parts, slots)
    return parts, grid, triplets


def assemble(path, parts, triplets):
    """One ledger shared by MusicXML and analysis."""
    key, mode = key_fit(parts)
    chords = {}
    ledger = []
    for k, line in zip(IDS, parts, strict=True):
        chords[k] = []
        for n in line:
            event = Event(n.a, n.b, n.p, k, n.strength, n.attack)
            chords[k].append(Chord(n.x, n.y, (event,)))
            ledger.append([CATALOG[k].name, n.x, n.y, n.p, n.a, n.b])
    bars = np.arange(path.bars + 1) * round(path.bar * Q)
    qtimes = path.time(np.arange(int(np.ceil(path.length)) + 1))
    if path.length % 1:
        qtimes[-1] += (1 - path.length % 1) * np.median(np.diff(path.times)) * path.ppq
    score = Score(Grid(qtimes, bars, triplets), chords, key, mode, {})
    return score, ledger
