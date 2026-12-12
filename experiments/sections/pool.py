"""Form a union of proposed attacks seen through slightly different acoustic conditions."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from orchestra.parts import NTRAIN

from .context import matrix, scores


@dataclass(frozen=True)
class Proposals:
    meta: np.ndarray
    support: np.ndarray
    prior: np.ndarray
    vote: np.ndarray
    features: np.ndarray


def clusters(starts, pitches, strength, view, n_views, tolerance=0.055):
    """Match one observation per view to an attack, with no bound on its instrument count.

    Fix the pivot first. A chain of almost coincident observations must not
    transitively collapse separate repetitions on a key.
    """
    lookup = defaultdict(list)
    ordered = np.argsort(-strength, kind="stable")
    for i in ordered:
        bucket = (int(pitches[i]), int(starts[i] // tolerance))
        lookup[bucket].append(i)
    used = np.zeros(len(starts), bool)
    result = []
    for i in ordered:
        if used[i]:
            continue
        pivot = starts[i]
        pitch = int(pitches[i])
        where = int(pivot // tolerance)
        row = np.full(n_views, -1, int)
        cost = np.full(n_views, np.inf)
        for j in (where, where - 1, where + 1):
            for k in lookup.get((pitch, j), ()):
                dt = abs(starts[k] - pivot)
                if dt > tolerance or used[k]:
                    continue
                used[k] = True
                error = dt - 0.025 * strength[k]
                if error < cost[view[k]]:
                    cost[view[k]] = error
                    row[view[k]] = k
        result.append((float(pivot), pitch, row))
    return np.array([row for a, p, row in sorted(result, key=lambda r: r[:2])], int).reshape(
        -1, n_views
    )


def gather(arr, index):
    mask = index >= 0
    return arr[index.clip(min=0)] * mask.reshape((*mask.shape,) + (1,) * (arr.ndim - 1))


def reduce_views(blocks, weights):
    """Return one recording's pooled features without reading references or metadata."""
    if not blocks or not any(len(d["meta"]) for d in blocks):
        raise ValueError("No mixture evidence")
    if len({str(b["sha256"]) for b in blocks}) != 1:
        raise ValueError("Different recordings")
    active = [(k, d) for k, d in enumerate(blocks) if len(d["meta"])]
    if not all(np.array_equal(d["instruments"], blocks[0]["instruments"]) for _, d in active):
        raise ValueError("Instrument vocabularies differ")
    model_outputs = [scores(d, weights) for _, d in active]
    real, prior, raw = (np.concatenate(x, axis=0) for x in zip(*model_outputs, strict=True))
    flat = {k: np.concatenate([d[k] for _, d in active]) for k in ("meta", "prob", "emb", "repair")}
    t, _, pitch = flat["meta"][:, :3].T.astype(float)
    view = np.concatenate([np.full(len(d["meta"]), i, int) for i, d in active])
    reliability = np.where(view == 0, 1.3, 1.0)
    strength = reliability * (0.03 + 0.68 * real + 0.29 * flat["repair"])
    index = clusters(t, pitch, strength, view, len(blocks))
    weight = gather(strength, index)
    weight /= weight.sum(1, keepdims=True)

    def mean(x):
        return np.einsum("ij,ij...->i...", weight, gather(x, index))

    summary = {k: mean(x) for k, x in flat.items()}
    summary["instruments"] = blocks[0]["instruments"]
    meta = summary["meta"]
    meta[:, 2] = meta[:, 2].round()
    # Prevent drift when a single weak pitch candidate lies one frame away.
    meta[:, 1] = np.maximum(meta[:, 1], meta[:, 0] + 0.02)
    dreal = gather(real, index)
    section = gather(prior[:, :NTRAIN], index)
    votes = section * dreal[:, :, None]
    count = (index >= 0).sum(axis=1)
    timing = gather(t, index)
    deviation = np.sqrt((((timing - meta[:, 0, None]) ** 2) * weight).sum(axis=1))
    duration = gather(flat["meta"][:, 1] - flat["meta"][:, 0], index)
    strengths = np.column_stack(
        [
            count,
            index[:, 0] >= 0,
            dreal[:, 0],
            dreal.max(1),
            dreal.mean(1),
            (dreal > 0.4).sum(axis=1),
            deviation,
            duration.max(1),
            duration[:, 0],
            gather(flat["repair"], index).max(1),
        ]
    )
    support = mean(real)
    averaged = mean(prior)
    # Disagreement, missing detections, and the strongest individual report
    # differ from the average vote on the mono signal.
    additional = np.stack(
        [
            section[:, 0],
            section.max(1),
            votes[:, 0],
            votes.max(1),
            votes.mean(1),
            (votes > 0.16).sum(1),
            section.std(1),
        ],
        axis=2,
    )
    order = np.argsort(meta[:, 0], kind="stable")
    core = matrix(summary, support, averaged, mean(raw)).reshape(len(index), NTRAIN, -1)
    plus = np.broadcast_to(strengths[:, None, :], (len(index), NTRAIN, strengths.shape[1]))
    x = np.concatenate([core, additional, plus], axis=2).astype(np.float32)
    return Proposals(meta[order], support[order], averaged[order], votes.mean(1)[order], x[order])


def regions(blocks, weights, seconds=60, margin=20):
    """Bound neighbor memory. Each pooled onset owns one non-overlapping interval."""
    from .views import KEYS

    length = float(blocks[0]["seconds"])
    if seconds <= 0 or margin < 20:
        raise ValueError("Require a positive interval and sufficient context")
    for start in range(0, int(np.ceil(length)), seconds):
        stop = start + seconds
        subset = []
        for d in blocks:
            time = d["meta"][:, 0]
            use = (time >= start - margin) & (time < stop + margin)
            subset.append({**d, **{k: d[k][use] for k in KEYS}})
        # A soft region can be absent from the mixture and still contain
        # notes in another view. Skip only when all observations are empty.
        if all(not len(b["meta"]) for b in subset):
            continue
        all_rows = reduce_views(subset, weights)
        a = all_rows.meta[:, 0]
        inside = (a >= start) & (a < stop)
        if inside.any():
            yield Proposals(**{k: v[inside] for k, v in vars(all_rows).items()})
