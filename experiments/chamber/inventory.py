"""Estimate an unordered inventory when the performer list is withheld."""

from itertools import combinations_with_replacement

import numpy as np

from .trajectory import chairs, support, trace

VOCABULARY = (*range(7), 8, 9, 10, 11, 17)


def voice_count(d):
    """Typical upper texture after trimming the last few frames of each sound."""
    t, b, _ = d["notes"].T
    if len(t) == 0:
        raise ValueError("No pitched observations")
    release = b - np.minimum(0.025, 0.12 * (b - t))
    grid = np.arange(t.min(), b.max(), 0.025)
    occupied = np.searchsorted(np.sort(t), grid, side="right") - np.searchsorted(
        np.sort(release), grid, side="right"
    )
    return int(np.clip(np.quantile(occupied[occupied > 0], 0.82, method="higher"), 1, 6))


def rank(d, *, limit=5, portfolio=None, share=0.25, repeat_cost=0.65):
    """Choose instrumentation for a set of independently inferred lines.

    Conventional string, wind and brass ensembles receive a soft prior.
    Mixed and nonstandard combinations stay in competition.
    """
    vocabulary = chairs(VOCABULARY)
    k = voice_count(d)
    terms = np.zeros((len(d["notes"]), k))
    parts = trace(d, terms, width=24)
    _, pooled, gap = support(d, vocabulary)
    if portfolio is not None:
        heads = portfolio[:, [VOCABULARY.index(c.section) for c in vocabulary]]
        pooled = np.maximum(pooled, 1.0e-6) ** (1 - share) * np.maximum(heads, 1.0e-6) ** share
    t, b, p = d["notes"].T
    weight = np.clip(np.sqrt(b - t), 0.22, 1.0)
    low = np.array([s.part.low for s in vocabulary])
    high = np.array([s.part.high for s in vocabulary])
    nominal = low + 0.375 * (high - low)
    register = np.minimum(((p[:, None] - nominal) / 10.0) ** 2, 4.0)
    local = np.log(0.014 + pooled) - np.minimum(8.0, gap * 2.0) - 0.53 * register
    ids = np.array([v.section for v in vocabulary])
    score = []
    for i in range(k):
        member = parts == i
        w = weight * member
        w /= max(w.sum(), 1.0e-6)
        mean_prob = w @ pooled
        row = 0.64 * (w @ local) + 0.36 * (np.log(0.014 + mean_prob) - np.minimum(6.0, w @ gap))
        score.append(row)
    score = np.array(score)
    # Broadcast the few thousand discrete possibilities over the voice axis.
    indices = np.array(list(combinations_with_replacement(range(len(vocabulary)), k)))
    proposed = ids[indices]
    family = np.where(proposed >= 8, 2, np.where(proposed >= 4, 1, 0))
    family[proposed == 17] = 1
    homogeneous = family.min(axis=1) == family.max(axis=1)
    repeated = np.diff(proposed, axis=1) == 0
    extra = (repeated & ~np.isin(proposed[:, 1:], [5, 8])).sum(axis=1)
    if k > 2:
        extra += (repeated[:, 1:] & repeated[:, :-1]).sum(axis=1)
    conventional = homogeneous * (0.35 * k)
    conventional += np.isin(proposed, [1, 9, 4]).any(axis=1) * homogeneous * 0.36
    total = score[np.arange(k), indices].sum(axis=1) + conventional - repeat_cost * extra
    order = np.argsort(-total, kind="stable")
    return [(tuple(sorted(map(int, proposed[i]))), float(total[i])) for i in order[:limit]]
