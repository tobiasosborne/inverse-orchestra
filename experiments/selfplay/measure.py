"""One-to-one note matches. Training groups only exact simultaneous unisons."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from orchestra.parts import PARTS


def pairs(reference, predicted, *, sections=True, tolerance=0.1, release=False, support=None):
    """Maximum cardinality, then minimum total absolute lag."""
    matched = []
    for p in np.intersect1d(reference[:, 2], predicted[:, 2]):
        left = np.flatnonzero(reference[:, 2] == p)
        right = np.flatnonzero(predicted[:, 2] == p)
        a, b = reference[left], predicted[right]
        delta = abs(a[:, 0, None] - b[:, 0])
        ok = delta <= tolerance + 1e-8
        if sections:
            ok &= a[:, 3, None] == b[:, 3]
        if release:
            ok &= (
                abs(a[:, 1, None] - b[:, 1])
                <= np.maximum(0.05, 0.2 * (a[:, 1] - a[:, 0]))[:, None] + 1.0e-8
            )
        priority = delta if support is None else delta + 0.02 * (1 - support[right][None])
        i, j = linear_sum_assignment(np.where(ok, priority, 1 + len(a) + len(b)))
        good = ok[i, j]
        matched.extend(zip(left[i[good]], right[j[good]], strict=True))
    return np.asarray(matched, int).reshape(-1, 2)


def labels(ref, evidence):
    keys, inverse = np.unique(ref[:, [0, 2]], axis=0, return_inverse=True)
    groups = ref[np.unique(inverse, return_index=True)[1]]
    assert np.array_equal(keys, groups[:, [0, 2]])
    selected = pairs(groups, evidence.meta, sections=False, support=evidence.support)
    output = np.zeros((len(evidence.meta), len(PARTS)), np.float32)
    for i, j in selected:
        output[j, ref[inverse == i, 3].astype(int)] = 1
    return output


def rates(truth, proposed, matched):
    return {
        "reference": int(truth),
        "predicted": int(proposed),
        "matches": int(matched),
        "precision": float(matched / max(1, proposed)),
        "recall": float(matched / max(1, truth)),
        "f1": float(2 * matched / max(1, truth + proposed)),
    }


def score(ref, guess):
    def criterion(**kwargs):
        return rates(len(ref), len(guess), len(pairs(ref, guess, **kwargs)))

    sections = {}
    for i, part in enumerate(PARTS):
        a, b = ref[ref[:, 3] == i], guess[guess[:, 3] == i]
        sections[part.name] = rates(len(a), len(b), len(pairs(a, b)))
    return {
        "section": criterion(),
        "pitch": criterion(sections=False),
        "strict": criterion(tolerance=0.05),
        "hold": criterion(release=True),
        "parts": sections,
    }
