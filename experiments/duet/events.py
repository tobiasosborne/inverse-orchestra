"""Generate competing player hypotheses for each pitch attack in a mixture."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import maximum_filter1d

from .auditory import FPS


def grouped(d):
    result = np.array(d["base"], float, copy=True)
    # GM strings including solo violin map to the supplied violin chair.
    result[:, 3] = np.isin(result[:, 3], [40, 41, 42, 43, 44, 45, 48, 49, 50, 51])
    return result


def simple(d, s):
    native = grouped(d)
    m = d["meta"][d["repair"] > 0, :3]
    det = np.column_stack([m, m[:, 2] >= 65])
    split = np.vstack(
        [
            np.column_stack([s[name + "_notes"][:, :3], np.full(len(s[name + "_notes"]), k)])
            for k, name in enumerate(("pf", "vn"))
        ]
    )
    return {"grouped": native, "register": det, "separated": split}


def clusters(proposals):
    """Match nearby detectors on the same pitch, allowing two player labels later."""
    groups = defaultdict(list)
    for k, data in enumerate(proposals):
        for i, (a, b, p, w) in enumerate(data):
            if b > a and 21 <= p <= 108:
                priority = (1.0 if k in (0, 1) else 0.58 if k in (2, 3) else 0.22) * (
                    0.22 + 0.78 * w
                )
                groups[int(p)].append((float(a), float(b), k, i, float(priority)))
    cells = []
    for p, items in groups.items():
        items.sort(key=lambda c: -c[-1])
        times = []
        matched = []
        for a, b, k, i, w in items:
            j = min(range(len(times)), key=lambda t: abs(times[t] - a), default=-1)
            if j < 0 or abs(times[j] - a) > 0.062:
                times.append(a)
                matched.append({})
                j = len(times) - 1
            if k not in matched[j]:
                matched[j][k] = (a, b, i, w)
        for t, box in zip(times, matched, strict=True):
            cells.append((t, p, box))
    result = sorted(cells, key=lambda v: v[:2])
    if not result:
        raise ValueError("No duet candidates")
    ix = np.array(
        [[b[k][2] if k in b else -1 for k in range(len(proposals))] for t, p, b in result]
    )
    return np.array([t for t, p, b in result]), np.array([p for t, p, b in result]), ix


def context(t, p, present):
    count = np.flatnonzero(present)
    if not len(count):
        return np.zeros((len(t), 9))
    dt = t[count] - t[:, None]
    dp = p[count] - p[:, None]
    chord = abs(dt) < 0.055
    cols = [chord.sum(axis=1), np.sum(chord & (dp > 0), axis=1), np.sum(chord & (dp < 0), axis=1)]
    for sign in (-1, 1):
        gap = sign * dt
        for distance in (0, 4, 127):
            cols.append(np.min(np.where((gap > 0.045) & (abs(dp) <= distance), gap, 5.0), axis=1))
    return np.column_stack(cols)


def maps(x, t, p):
    index = np.rint(t * 100).astype(int)[:, None] + np.arange(-6, 11)
    sample = x[:, index.clip(0, x.shape[1] - 1), p[:, None] - 21].astype(float) / 255
    return np.column_stack(
        [
            sample[0].max(axis=1),
            sample[0].argmax(axis=1),
            sample[1].mean(axis=1),
            sample[1, :, :5].mean(axis=1),
            sample[1, :, 7:].mean(axis=1),
            sample[1].max(axis=1),
            sample[2].max(axis=1),
        ]
    )


def harmonic(levels, t, p):
    # Three bands summarize the fundamental, lower partials and upper partials.
    index = np.rint(t * FPS).astype(int)[:, None] + np.array(
        [-6, -3, -1, 0, 1, 2, 4, 7, 11, 18, 26]
    )
    a = levels[:, index.clip(0, levels.shape[1] - 1), p[:, None] - 21].astype(float) / 1.5
    output = []
    for channel in (a[0], a[1], a[1] - a[0]):
        pre = channel[:, :2].mean(1)
        attack = channel[:, 3:7].max(1)
        body = channel[:, 6:9].mean(1)
        output.extend(
            [
                pre,
                attack,
                body,
                attack - pre,
                body - attack,
                channel[:, 3],
                channel[:, 9:].mean(1),
                channel[:, 2:7, 1].argmax(1),
            ]
        )
    return np.column_stack(output)


def evidence(d, s=None, levels=None):
    native = grouped(d)
    raw = np.column_stack([d["meta"][:, :3], d["repair"]])
    items = [
        raw,
        np.column_stack([native[:, :3], np.ones(len(native)) * 0.99]),
    ]
    if s is not None:
        items.extend([s["pf_notes"], s["vn_notes"], s["pf_weak"], s["vn_weak"]])
    t, p, ix = clusters(items)
    direct = ix[:, 1] >= 0
    attr = np.where(direct, native[ix[:, 1], 3], -1) if len(native) else np.full(len(t), -1)
    columns = [
        p,
        direct,
        attr,
        context(t, p, direct),
        context(t, p, attr == 1),
        context(t, p, attr == 0),
    ]
    lengths = []
    for k, events in enumerate(items):
        ids = ix[:, k]
        values = np.zeros((len(t), 4))
        ok = ids >= 0
        values[ok] = events[ids[ok]]
        a, b, _, conf = values.T
        columns.extend([ok, conf, np.where(ok, a - t, 0), b - a])
        lengths.append(b - a)
    positions = ix[:, 0].clip(0)
    cols = [
        list(d["instruments"]).index(k)
        for k in ("piano", "violin", "viola", "cello", "string_ensemble")
    ]
    for arr in (d["prob"][:, cols], d["meta"][:, 3:], d["shape"]):
        columns.append(np.where((ix[:, :1] >= 0), arr[positions], 0))
    if s is not None:
        prob = []
        for k, name in enumerate(("pf", "vn")):
            v = maps(s[name + "_maps"], t, p)
            prob.append(v)
            columns.extend([v, context(t, p, ix[:, k + 2] >= 0)])
        columns.extend([prob[1] - prob[0], harmonic(levels, t, p)])
    beat = maximum_filter1d(d["beat"].astype(float), size=5, axis=1)
    columns.append(beat[:, np.rint(t * 50).astype(int).clip(0, beat.shape[1] - 1)].T)
    x = np.column_stack(columns).astype(np.float32)
    fallback = np.maximum(0.04, np.max(np.column_stack(lengths), axis=1))
    candidates = np.column_stack([t, t + fallback, p])
    return x, candidates
