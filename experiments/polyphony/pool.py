"""One vote per view. A nearby unused observation can seed a second attack."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from experiments.sections.context import NAMES, matrix, scores
from experiments.sections.pool import gather
from experiments.sections.views import KEYS
from orchestra.parts import NTRAIN

SLOTS = 5
TOLERANCE = 0.055


def clusters(starts, pitches, strength, view, n_views=SLOTS, tolerance=TOLERANCE):
    """Match one candidate from each other view and consume only the chosen rows."""
    order = np.argsort(-strength, kind="stable")
    index = {}
    for i in order:
        index.setdefault((pitches[i], int(starts[i] // tolerance)), []).append(i)
    used = np.zeros(len(starts), bool)
    rows = []
    for i in order:
        if used[i]:
            continue
        row = np.full(n_views, -1, int)
        cost = np.full(n_views, np.inf)
        row[view[i]] = i
        center = starts[i]
        cell = int(center // tolerance)
        for t in (cell, cell - 1, cell + 1):
            for j in index.get((pitches[i], t), ()):
                k = view[j]
                dt = abs(center - starts[j])
                if used[j] or k == view[i] or dt > tolerance:
                    continue
                # A strong first strike must not steal a much closer vote
                # from a second strike reported by that same observer.
                cell_j = int(starts[j] // tolerance)
                if dt > 0.006 and any(
                    view[other] == view[i]
                    and not used[other]
                    and abs(starts[other] - starts[j])
                    + 0.025 * (strength[i] - strength[other])
                    + 0.006
                    < dt
                    for slot in (cell_j, cell_j - 1, cell_j + 1)
                    for other in index.get((pitches[i], slot), ())
                ):
                    continue
                value = dt - 0.025 * strength[j]
                if value < cost[k]:
                    row[k] = j
                    cost[k] = value
        used[row[row >= 0]] = True
        rows.append(row)
    return np.asarray(rows, int).reshape(-1, n_views)


@dataclass(frozen=True)
class Group:
    meta: np.ndarray
    support: np.ndarray
    prior: np.ndarray
    timbre: np.ndarray
    present: np.ndarray
    base: np.ndarray
    local: np.ndarray
    hidden: np.ndarray


def repetition(meta, present, support):
    """Measure competition for one attack versus a second strike with its own release."""
    onset, end, p = meta[:, :3].T
    order = np.lexsort((onset, p))
    values = []
    for direction in (1, -1):
        previous = np.empty(len(p), int)
        previous[order] = np.roll(order, direction)
        dt = direction * (onset - onset[previous])
        valid = (dt >= 0) & (dt < 1.6) & (p[previous] == p) & (previous != np.arange(len(p)))
        release = abs(end - end[previous])
        overlap = np.sum(present & present[previous], axis=1)
        gap = (onset - end[previous]) if direction > 0 else (onset[previous] - end)
        row = np.column_stack(
            [
                dt,
                release,
                overlap,
                gap,
                support[previous],
                support - support[previous],
                np.exp(-dt.clip(0, 5) / 0.08) * support[previous],
            ]
        )
        values.append(np.where(valid[:, None], row, 0))
    return np.column_stack(values)


def neighborhood(group):
    """Connect nearby gestures and follow the section across successive chords."""
    start, end, p = group.meta[:, :3].T
    _, indices = cKDTree(start[:, None]).query(start[:, None], k=min(len(start), 48))
    indices = indices.reshape(len(start), -1)
    dt = start[indices] - start[:, None]
    dp = abs(p[indices] - p[:, None])
    gap = np.where(dt >= 0, start[indices] - end[:, None], start[:, None] - end[indices])
    near = np.exp(-np.abs(dt) / 1.4) * (abs(dt) > 0.075) * (abs(dt) < 3.0)
    continuation = near * np.exp(-abs(gap) / 0.085 - dp / 5)
    chord = np.exp(-0.5 * (dt / 0.045) ** 2) * (dp > 0)
    section = group.prior[:, :NTRAIN]
    activity = section * group.support[:, None]
    linked = activity[indices]
    # The strongest earlier/later candidate for this section, and evidence
    # for the same instrument on another pitch in the current chord.
    out = []
    for weights in (
        continuation * (dt < 0),
        continuation * (dt > 0),
        chord,
        near * (dp == 0),
        near * (dp < 5),
    ):
        support = weights[:, :, None] * linked
        out.extend(
            [support.max(axis=1), support.sum(axis=1) / (weights.sum(axis=1, keepdims=True) + 0.15)]
        )
    # Local tendency to double the strongest candidate, without a work ID.
    primary = section.argmax(axis=1)
    on_top = np.take_along_axis(linked, primary[:, None, None], axis=2)
    ref = near[:, :, None] * on_top
    out.extend(
        [
            (ref * linked).sum(axis=1) / (ref.sum(axis=1) + 0.20),
            (chord[:, :, None] * linked).sum(axis=1) - section,
        ]
    )
    return np.stack(out, axis=-1).astype(np.float32)


def reduce(blocks, weights, mono):
    if len(blocks) not in (1, 3, SLOTS) or len({str(b["sha256"]) for b in blocks}) != 1:
        raise ValueError("Pass one recording's primary, primary with shifts, or five views")
    columns = (0, 3, 4) if len(blocks) == 3 else tuple(range(len(blocks)))
    active = [
        (k, d)
        for k, d in zip(columns, blocks, strict=True)
        if len(d["meta"]) and not (mono and k in (1, 2))
    ]
    if not active:
        return None
    if not all(np.array_equal(d["instruments"], blocks[0]["instruments"]) for _, d in active):
        raise ValueError("Different instrument vocabularies")
    outputs = [scores(d, weights) for _, d in active]
    real, prior, raw = (np.concatenate(z) for z in zip(*outputs, strict=True))
    flat = {k: np.concatenate([d[k] for _, d in active]) for k in KEYS}
    starts, _, p = flat["meta"][:, :3].T
    view = np.concatenate([np.full(len(d["meta"]), k, int) for k, d in active])
    strength = np.where(view == 0, 1.3, 1.0) * (0.03 + 0.68 * real + 0.29 * flat["repair"])
    index = clusters(starts, p, strength, view)
    w = gather(strength, index)
    w /= w.sum(axis=1, keepdims=True)
    time = gather(starts, index)
    mean_t = (w * time).sum(axis=1)
    order = np.lexsort((gather(p, index).max(axis=1), mean_t))
    w, index, time = w[order], index[order], time[order]

    def mean(x):
        return np.einsum("nv,nv...->n...", w, gather(x, index))

    present = index >= 0
    count = present.sum(axis=1)
    summary = {k: mean(flat[k]) for k in ("meta", "prob", "emb", "repair")}
    summary["instruments"] = blocks[0]["instruments"]
    m = summary["meta"]
    m[:, 2] = m[:, 2].round()
    m[:, 1] = np.maximum(m[:, 1], m[:, 0] + 0.01)
    support = mean(real)
    averaged = mean(prior)
    names = summary["instruments"].tolist()
    tim = summary["prob"][:, [names.index(n) for n in NAMES]]
    sections = gather(prior[:, :NTRAIN], index)
    detections = gather(real, index)
    votes = sections * detections[:, :, None]
    a = gather(flat["meta"][:, 1], index)
    hold = a - time
    timing = np.sqrt((w * (time - m[:, 0, None]) ** 2).sum(axis=1))
    releases = np.sqrt((w * (a - m[:, 1, None]) ** 2).sum(axis=1))
    strength_features = np.column_stack(
        [
            count,
            present[:, 0],
            present[:, 1:3].sum(axis=1),
            present[:, 3:].sum(axis=1),
            detections[:, 0],
            detections.max(axis=1),
            detections.sum(axis=1) / count,
            (detections > 0.40).sum(axis=1),
            timing,
            releases,
            hold.max(axis=1),
            hold[:, 0],
            gather(flat["repair"], index).max(axis=1),
            np.full(len(m), float(mono)),
            repetition(m, present, support),
            mean(flat["shape"]),
            m[:, 3:],
        ]
    ).astype(np.float32)
    core = matrix(summary, support, averaged, mean(raw)).reshape(len(m), NTRAIN, -1)
    evidence = np.stack(
        [
            sections[:, 0],
            sections.max(1),
            votes[:, 0],
            votes.max(1),
            votes.mean(1),
            votes.sum(1) / count[:, None],
            (votes > 0.16).sum(1),
            sections.std(1),
            votes[:, 1:3].max(1),
            votes[:, 3:].max(1),
            abs(votes[:, 1] - votes[:, 2]),
            abs(votes[:, 3] - votes[:, 4]),
        ],
        axis=2,
    )
    base = np.concatenate([core, evidence], axis=2).astype(np.float32)
    latent = np.column_stack([mean(flat["emb"]), mean(flat["hidden"])]).astype(np.float32)
    return Group(m, support, averaged, tim, present, base, strength_features, latent)


def windows(blocks, seconds=36, margin=18):
    """Context is bounded. An onset is emitted only by its central interval."""
    for left in range(0, int(np.ceil(float(blocks[0]["seconds"]))), seconds):
        right = left + seconds
        subset = []
        for d in blocks:
            on = d["meta"][:, 0]
            use = (on >= left - margin) & (on < right + margin)
            subset.append({**d, **{k: d[k][use] for k in KEYS}})
        yield left, right, subset
