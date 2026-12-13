"""Printed signature changes need sustained evidence beyond a local tonic shift."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np

from orchestra.notation import MAJOR, MINOR
from symphony.quantize import keys

from .evidence import average, distributions, features, logits, unit

FIFTHS = np.arange(-7, 8)
TONIC = 7 * FIFTHS % 12
PROFILES = np.array(
    [
        [unit(np.roll(h - h.mean(), (7 * k + a) % 12)) for h, a in ((MAJOR, 0), (MINOR, 9))]
        for k in FIFTHS
    ]
)
DIATONIC = np.isin((np.arange(12)[None, :] - TONIC[:, None]) % 12, [0, 2, 4, 5, 7, 9, 11])
MINIMUM = 6


def cuts(index):
    return np.r_[0, np.flatnonzero(np.diff(index) != 0) + 1, len(index)]


def modes(profile, index):
    """Keep a single major or minor reading through a run of unchanged fifths."""
    mode = np.zeros(len(index), int)
    for a, b in pairwise(cuts(index)):
        k = index[a]
        roots = [TONIC[k], (TONIC[k] + 9) % 12]
        h = profile[a:b]
        scores = PROFILES[k] @ unit(h[:, 0].sum(axis=0))
        scores += 0.28 * unit(h[:, 1].sum(axis=0))[roots] + 0.14 * h[-1, 6, roots]
        mode[a:b] = int(scores[1] > scores[0])
    return mode


def tonal(histogram):
    return np.einsum("bp,kmp->bkm", unit(histogram), PROFILES).max(axis=2)


def likelihood(profile, activity, weights):
    """Combine two phrase scales with a fixed tonic and diatonic check."""
    short = tonal(average(profile[:, 0], 4))
    if weights is None:
        broad = unit(average(profile[:, 0], 14))
        combined = 10 * short + 4 * (broad @ DIATONIC.T)
    else:
        wide = features(profile)
        narrow = np.concatenate(
            [
                unit(average(profile[:, 0], 1))[:, None, :],
                unit(average(profile, 5)),
                unit(average(profile[:, 0], 14))[:, None, :],
            ],
            axis=1,
        )
        learned = 0.55 * logits(wide, weights) + 0.25 * logits(narrow, weights)
        combined = learned[:, TONIC] + 3 * short
    return (combined - 0.075 * abs(FIFTHS)) * activity[:, None]


def path(scores, price=18.0, minimum=MINIMUM):
    """Exact minimum-run Viterbi. Keep the best start so far for each ending key."""
    size, states = scores.shape
    if size < 2 * minimum:
        return np.full(size, scores.sum(axis=0).argmax(), int)
    prefix = np.vstack([np.zeros(states), np.cumsum(scores, axis=0)])
    distance = abs(FIFTHS[:, None] - FIFTHS)
    cost = price * (1 + 0.03 * distance)
    np.fill_diagonal(cost, np.inf)
    best = np.zeros(states)
    start = np.zeros(states, int)
    previous = np.full(states, -1, int)
    ends = np.zeros_like(prefix)
    links = []
    for b in range(size + 1):
        a = b - minimum
        if a >= minimum:
            options = ends[a, :, None] - cost
            change = options.max(axis=0) - prefix[a]
            improve = change > best
            previous[improve] = options.argmax(axis=0)[improve]
            start[improve] = a
            best = np.maximum(best, change)
        ends[b] = prefix[b] + best
        links.append((start.copy(), previous.copy()))
    chosen = np.empty(size, int)
    k = ends[size].argmax()
    while size:
        a, prev = links[size]
        chosen[a[k] : size] = k
        size, k = a[k], prev[k]
    return chosen


def refine(meter, profile, activity, index):
    """Recover a sharp change point after region selection on blurred profiles."""
    edges = cuts(index)
    if len(edges) == 2:
        return index
    local = (7 * tonal(profile[:, 0]) + 2 * profile[:, 0] @ DIATONIC.T) * activity[:, None]
    prefix = np.vstack([np.zeros(len(FIFTHS)), np.cumsum(local, axis=0)])
    output = index.copy()
    for i, b in enumerate(edges[1:-1], 1):
        left, right = index[b - 1], index[b]
        lo = max(b - 10, edges[i - 1] + MINIMUM)
        hi = min(b + 10, edges[i + 1] - MINIMUM)
        positions = np.arange(lo, hi + 1)
        meter_change = (meter[positions, :2] != meter[positions - 1, :2]).any(axis=1)
        benefit = prefix[positions, left] - prefix[positions, right] - 0.08 * abs(positions - b)
        benefit += 2 * meter_change + 0.5 * activity[positions]
        edges[i] = positions[benefit.argmax()]
    for (a, b), c in zip(pairwise(edges), cuts(index)[:-1], strict=True):
        output[a:b] = index[c]
    return output


def baseline(data):
    """Run the original estimator on exactly the observations under revision."""
    events = [
        SimpleNamespace(start=0.0, end=t, pitch=int(p), confidence=c, part=8)
        for _, _, p, _, t, c in data.notes
    ]
    states = keys(events, data.notes[:, 0], data.edges)
    return np.array([k for k, m in states]), np.array([int(m == "minor") for k, m in states])


def supported(data):
    return len(np.unique(data.notes[:, 2] % 12)) >= 3 and data.notes[:, 5].sum() >= 1.5


def infer(data, weights=None, *, price=18.0, one=False, prior=True):
    profile, activity = distributions(data)
    scores = likelihood(profile, activity, weights)
    if prior:
        # A stable reading from a different profile is weak independent
        # evidence, especially when the alternatives use opposite accidentals.
        conventional = baseline(data)[0]
        if np.all(conventional == conventional[0]):
            scores += 0.5 * (FIFTHS == conventional[0]) * activity[:, None]
    if one:
        index = np.full(len(scores), scores.sum(axis=0).argmax(), int)
    else:
        index = refine(data.meter, profile, activity, path(scores, price))
    # Neutral choice for a completely empty input array.
    if not activity.any():
        index.fill(7)
    return FIFTHS[index], modes(profile, index)
