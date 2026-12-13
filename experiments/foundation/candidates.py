"""One fixed inventory for low-string inference and its controls."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from orchestra.parts import PERC

LOW = (10, 11)
SOURCE = (3, 4, 6, 7, 8, 9, 10, 11, 17)
VOICES = (
    "cello",
    "double_bass",
    "viola",
    "bassoon",
    "timpani",
    "string_ensemble",
    "trombone",
    "tuba",
)
MIN, MAX = 23, 82
JITTER = 0.055


@dataclass(frozen=True)
class Inventory:
    meta: np.ndarray
    owners: np.ndarray
    anchor: np.ndarray
    direct: np.ndarray
    octave: np.ndarray
    context: np.ndarray
    detector: np.ndarray


def raw(views):
    """Retain low-confidence alternate observations of the mixture too."""
    times = []
    data = []
    for j, d in enumerate(views):
        keep = (d["meta"][:, 2] >= MIN) & (d["meta"][:, 2] <= MAX)
        m = d["meta"][keep].astype(float)
        names = d["instruments"].tolist()
        s = d["shape"][keep]
        q = d["prob"][keep][:, [names.index(k) for k in VOICES]]
        # Confidence, previous and current frame strength and transient support.
        repair = d["repair"][keep]
        times.append(m[:, :3])
        data.append(
            np.column_stack(
                [
                    np.maximum(repair, m[:, 4]),
                    repair,
                    m[:, 4],
                    s[:, 0],
                    s[:, 4],
                    s[:, 8:16].max(axis=1),
                    s[:, 16:].max(axis=1),
                    np.full(len(m), j == 0),
                    q,
                ]
            )
        )
    if not times:
        return np.empty((0, 3)), np.empty((0, 8 + len(VOICES)))
    return np.vstack(times), np.vstack(data)


def inventory(attacks, views):
    """Physical pitches first. Fill gaps with the other member of a possible octave."""
    starts = defaultdict(list)
    rows = []

    def add(meta, anchor, origin):
        t, b, p = meta
        key = int(p), int(t / JITTER)
        if any(
            abs(t - a) < JITTER for h in range(key[1] - 1, key[1] + 2) for a in starts[key[0], h]
        ):
            return
        starts[key].append(t)
        rows.append((float(t), float(b), int(p), anchor, origin))

    # Group simultaneous labels for an observation, preserving existing identities.
    groups = defaultdict(list)
    for i, a in enumerate(attacks):
        if MIN <= a.pitch <= MAX and a.part != PERC:
            groups[a.start, a.pitch].append(i)
    for _, ids in sorted(groups.items()):
        anchor = max(ids, key=lambda i: (attacks[i].part in LOW, attacks[i].affinity))
        a = attacks[anchor]
        rows.append((a.start, a.end, a.pitch, anchor, 0))
        starts[a.pitch, int(a.start / JITTER)].append(a.start)
    raw_meta, raw_data = raw(views)
    for j in np.argsort(-raw_data[:, 0], kind="stable"):
        if raw_data[j, 0] < 0.16:
            break
        add(raw_meta[j], -1, 1)
    # A virtual pitch never supplies the source of a second virtual pitch.
    anchors = tuple(rows)
    for shift in (-12, 12, -24):
        for a, b, p, j, k in anchors:
            if k != 0 or not MIN <= p + shift <= 68:
                continue
            add((a, b, p + shift), j, shift)
    rows.sort()
    table = np.array(rows).reshape(-1, 5)
    meta = table[:, :3]
    anchors = table[:, 3].astype(int)
    owners = np.full((len(meta), 2), -1, int)
    direct = np.zeros((len(meta), len(SOURCE) + 3))
    for j, (a, _, p, _, kind) in enumerate(rows):
        if kind:
            continue
        indices = groups[a, p]
        direct[j, 0] = len(indices)
        direct[j, 1] = max(attacks[i].confidence for i in indices)
        direct[j, 2] = max(attacks[i].affinity for i in indices)
        for i in indices:
            e = attacks[i]
            if e.part in LOW:
                owners[j, LOW.index(e.part)] = i
            if e.part in SOURCE:
                direct[j, 3 + SOURCE.index(e.part)] = e.affinity
    # Columns 0,1 count observations and closest timing, then separate
    # maxima and means of the raw strength, shape and timbre rows.
    detector = np.zeros((len(meta), 2 + 2 * raw_data.shape[1]))
    for p in np.intersect1d(meta[:, 2], raw_meta[:, 2]):
        rows = np.flatnonzero(meta[:, 2] == p)
        idx = np.flatnonzero(raw_meta[:, 2] == p)
        sort = idx[raw_meta[idx, 0].argsort()]
        t = raw_meta[sort, 0]
        lo, hi = np.searchsorted(t, meta[rows, 0] + np.array([[-0.068], [0.068]]))
        for i, l, h in zip(rows, lo, hi, strict=True):
            if l < h:
                sub = sort[l:h]
                v = raw_data[sub]
                detector[i] = np.r_[len(sub), np.min(abs(t[l:h] - meta[i, 0])), v.max(0), v.mean(0)]
    octaves, context = neighbors(meta, direct, detector)
    direct = np.column_stack(
        [meta[:, 2], np.minimum(4, meta[:, 1] - meta[:, 0]), table[:, 4], direct]
    )
    return Inventory(meta, owners, anchors, direct, octaves, context, detector)


def neighbors(meta, direct, detector):
    """Model the local bass register, continuing lines and plausible doubling partners."""
    t, end, p = meta.T
    columns = np.column_stack((direct, detector[:, [0, 2, 10, 11]]))
    # The first columns of the unexpanded table are the direct observation strength.
    act = direct[:, 0] > 0
    strength = direct[:, 2]
    targets = direct[:, [3 + SOURCE.index(k) for k in LOW]]
    cand = np.flatnonzero(act | (detector[:, 2] > 0.18))
    octaves = []
    for shift in (-12, 12, -24, 24):
        gather = np.zeros_like(columns)
        for key in np.unique(p):
            rows = np.flatnonzero(p == key)
            other = cand[p[cand] == key + shift]
            if not len(other):
                continue
            lo, hi = np.searchsorted(t[other], t[rows] + np.array([[-0.095], [0.095]]))
            for j, a, b in zip(rows, lo, hi, strict=True):
                if a < b:
                    ii = other[a:b]
                    w = np.exp(-0.5 * ((t[j] - t[ii]) / 0.060) ** 2)
                    gather[j] = (columns[ii] * w[:, None]).max(axis=0)
        octaves.append(gather)
    # Only observed events vote on context. Bounded neighborhoods for long audio.
    active = np.flatnonzero(act)
    if not len(active):
        return np.column_stack(octaves), np.zeros((len(meta), 21))
    k = min(64, len(active))
    tree = cKDTree(t[active, None])
    blocks = []
    for a in range(0, len(p), 1024):
        ix = np.arange(a, min(len(p), a + 1024))[:, None]
        j = active[tree.query(t[ix], k=k)[1].reshape(len(ix), -1)]
        dt = t[j] - t[ix]
        dp = p[j] - p[ix]
        gap = np.where(dt >= 0, t[j] - end[ix], t[ix] - end[j])
        chord = np.exp(-0.5 * (dt / 0.055) ** 2)
        w = strength[j] * chord
        lower = w * (dp < 0)
        held = (t[ix] >= t[j]) & (t[ix] < end[j]) & (dp < 0)
        active_floor = np.where(held, p[j], 128).min(axis=1)
        out = [
            w.sum(axis=1),
            lower.sum(axis=1),
            lower.max(axis=1),
            (w * (dp > 0)).sum(axis=1),
            np.clip(p[ix[:, 0]] - active_floor, 0, 36),
        ]
        near = (abs(dt) > 0.075) * np.exp(-abs(dt) / 1.2)
        cont = np.exp(-abs(gap) * 4 - abs(dp) / 6) * near
        for g in (chord * (dp != 0), near * (dp == 0), cont * (dt < 0), cont * (dt > 0)):
            values = g[:, :, None] * targets[j]
            out.extend((values.max(axis=1), values.sum(axis=1)))
        blocks.append(np.column_stack(out))
    return np.column_stack(octaves), np.vstack(blocks)
