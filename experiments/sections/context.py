"""Link possible orchestral doublings through time and across simultaneous pitches."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from orchestra.evidence import blend, features, predict
from orchestra.parts import NTRAIN, PARTS

NAMES = (
    "flute",
    "oboe",
    "clarinet",
    "bassoon",
    "french_horn",
    "trumpet",
    "trombone",
    "timpani",
    "violin",
    "viola",
    "cello",
    "double_bass",
)


def scores(d, weights):
    x, graph = features(d)
    raw = predict(weights, x)
    real, prior = blend(d, raw, graph)
    return real, prior, raw[:, 1:]


def adjacency(d):
    """Rows are candidate attacks. Only nearby edges can carry evidence."""
    start, end, p = d["meta"][:, :3].T.astype(float)
    i, j = cKDTree(start[:, None]).query_pairs(2.2, output_type="ndarray").T
    i, j = np.r_[i, j], np.r_[j, i]
    dt = start[j] - start[i]
    dp = abs(p[j] - p[i])
    gap = np.where(dt >= 0, start[j] - end[i], start[i] - end[j])
    sim = np.sum(d["emb"][i].astype(float) * d["emb"][j], axis=1).clip(-1, 1)

    def graph(weight):
        m = csr_matrix((weight, (i, j)), shape=(len(p), len(p)))
        m.eliminate_zeros()
        return m

    close = np.abs(dt)
    passage = np.exp(-close / 1.1)
    link = (close > 0.06) * np.exp(-2.2 * close - 5 * np.abs(gap) - 0.18 * dp)
    yield graph(np.exp(-0.5 * (dt / 0.055) ** 2))
    yield graph(link * (dt < 0))
    yield graph(link * (dt > 0))
    yield graph(passage * (close > 0.12))
    yield graph(passage * (close > 0.12) * (dp < 6) * np.exp(4 * (sim - 1)))
    yield graph((dp == 0) * (close > 0.07) * passage)
    yield graph((dp == 12) * (close < 0.09))
    yield graph((close < 0.16) * (dp < 5) * (dp > 0))


def matrix(d, real, prior, raw):
    """Rows index attack then section. One learner shares evidence across registers."""
    meta = d["meta"]
    names = d["instruments"].tolist()
    tim = d["prob"][:, [names.index(k) for k in NAMES]]
    p = meta[:, 2, None]
    bounds = np.array([(v.low, v.high) for v in PARTS[:NTRAIN]])
    gaps = [p - bounds[:, 0], bounds[:, 1] - p]
    relative = gaps[0] / (bounds[:, 1] - bounds[:, 0])
    post = prior[:, :NTRAIN]
    proposal = post * real[:, None]
    strength = np.maximum(meta[:, 4], d["repair"])
    atom = [tim, post, raw, proposal, *gaps, relative, np.abs(relative - 0.5)]
    # What does each view say about the best competing section?
    for z in (post, tim):
        top = np.partition(z, -2, axis=1)[:, -2:]
        second = np.where(z == top[:, 1, None], top[:, 0, None], top[:, 1, None])
        atom.extend([second, z / (0.001 + second), z / (0.001 + z.sum(1, keepdims=True))])
    evidence = [
        np.broadcast_to(z[:, None], tim.shape)
        for z in [
            real,
            strength,
            d["repair"],
            meta[:, 2],
            meta[:, 1] - meta[:, 0],
            meta[:, 4],
            post.sum(1),
            tim.sum(1),
            post.max(1),
            tim.max(1),
        ]
    ]
    contour = []
    joint = []
    for graph in adjacency(d):
        scale = graph @ real[:, None]
        # How much evidence is there for this section in the surrounding
        # texture? If it is on another pitch does the proposed part agree?
        agg = graph @ proposal
        a = graph @ (tim * strength[:, None])
        contour.extend(
            [agg, a, agg / (0.1 + scale), a / (0.1 + scale), np.broadcast_to(scale, tim.shape)]
        )
        # Soft co-activity of two sections on the same neighboring notes.
        mass = graph @ (proposal * post.max(1, keepdims=True))
        joint.extend([mass, agg * post])
    shared = np.concatenate(
        [
            np.broadcast_to(z[None, :], tim.shape)[:, :, None]
            for z in (bounds[:, 0], bounds[:, 1], np.arange(NTRAIN))
        ],
        axis=2,
    )
    result = np.concatenate([np.stack([*atom, *evidence, *contour, *joint], 2), shared], axis=2)
    return result.reshape(len(meta) * NTRAIN, -1).astype(np.float32)
