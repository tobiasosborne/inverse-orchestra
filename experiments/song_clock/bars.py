"""Compete full bars, occasional pickups, and edits through held notes."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.special import logsumexp

from .evidence import FPS
from .follow import Path


@dataclass
class Edge:
    left: int
    right: int
    meter: int
    score: float
    edit: int = 0
    partial: bool = False
    posterior: float = 0.0


def landmarks(e, path):
    f = path.frames
    peak = lambda x: maximum_filter1d(x, 5)[f]
    strong = peak(e.down)
    entry = peak(e.phrase)
    harmony = peak(e.harmony)
    voice = peak(e.solo) * path.policy.vocal
    active = peak(e.onset)
    low = peak(e.bass)
    velocity = peak(e.velocity)
    release = maximum_filter1d(e.release, 13)[f]
    # Internal accents and true boundaries compete. A bass renewal and
    # a simultaneous change of chord have weight even without the detector.
    beat = np.maximum(peak(e.beat), strong)
    detail = (
        2.8 * harmony + 0.75 * low + 0.48 * active + 0.55 * entry + 0.35 * release + 0.3 * velocity
    )
    accent = 2.5 * strong + detail + 0.20 * voice
    support = np.maximum.reduce([beat, active, voice, harmony])
    return accent, support


def edit_prices(e, path, support):
    f = path.frames
    n = len(f)
    drop, add = np.full((2, n), np.inf)
    if n < 4:
        return drop, add
    local = median_filter(np.diff(f).astype(float), size=min(15, n - 1), mode="nearest")
    extent = (f[2:] - f[:-2]) / local[:-1]
    between = support[1:-1]
    # Does the next clear arrival follow a measurable relaxation?
    clearance = maximum_filter1d(e.rest, 17)[(f[2:] - 6).clip(0)]
    interval = np.diff(f) / local
    arrival = maximum_filter1d(e.harmony + 0.5 * e.bass + 0.5 * e.down, 5)[f[2:]]
    # A pulse inserted into a stable sonority must compete with one
    # stretched note. Require the singer and another sustained pitch
    # with evidence of clearance by the next arrival.
    on, off, _, voice, _, confidence = e.rows.T
    strong = confidence > 0.45

    def active(at, mask):
        start = np.sort(on[mask] * FPS)
        stop = np.sort(off[mask] * FPS)
        return np.searchsorted(start, at) - np.searchsorted(stop, at)

    # Compute actual active intervals directly at each pulse. Some attack
    # candidates decay just before a pulse and are not held through it.
    audible = active(f[1:-1], strong)
    vocal = active(f[1:-1], strong & (voice > 0))
    crossings = np.zeros(len(vocal))
    for k, i in enumerate(f[1:-1]):
        last = np.searchsorted(on, i / FPS)
        crossings[k] = np.sum(strong[:last] & (off[:last] * FPS > f[k + 2] + 9))
    clean = np.maximum(0, (audible - crossings) / np.maximum(1, audible))
    held = (vocal > 0) & (audible >= 2) & (clean >= 0.75)
    legal = (between < 0.55) & (extent > 1.45) & (extent < 2.8) & (arrival > 0.65) & held
    drop[1:-1] = np.where(
        legal, 1.30 + 2.45 * between - 0.58 * clearance + 0.34 * abs(extent - 1.95), np.inf
    )
    add[:-1] = np.where(
        (interval > 1.55) & (interval < 2.55),
        2.5 - np.maximum(e.onset, e.beat)[(f[:-1] + f[1:]) // 2],
        np.inf,
    )
    return drop, add


def edges(e, path, *, edits=True):
    counts = path.policy.meters
    n = len(path.frames)
    strength, support = landmarks(e, path)
    drop, add = edit_prices(e, path, support)
    price = 2.28
    heavy = (strength - price) * 1.25
    group = []
    for i in range(n):
        for k, m in enumerate(counts):
            cost = 0.10 * (m == 2) + 0.55 * (m == 5) + 0.78 * (m == 6)
            score = heavy[i] - cost + 0.20 * (path.phase[i] == 0)
            if m >= 4 and m % 2 == 0 and i + m // 2 < n:
                score += 0.16 * heavy[i + m // 2]
            j = i + m
            if j < n:
                group.append(Edge(i, j, k, float(score)))
            elif j - n < 3:
                # Model the final release, without generating a new downbeat
                # merely because a chord rings beyond the last detected pulse.
                group.append(Edge(i, n, k, float(score - 0.36 * (j - n))))
            if i == 0:
                for span in range(1, min(m, n)):
                    group.append(Edge(0, span, k, -0.58 - 0.18 * span, partial=True))
            if not edits:
                continue
            if j + 1 < n and np.isfinite(drop[j]):
                h = j
                group.append(Edge(i, j + 1, k, float(score - drop[h]), edit=h))
            if j - 1 < n and np.isfinite(add[i : j - 1]).any():
                h = i + int(np.argmin(add[i : j - 1]))
                group.append(Edge(i, j - 1, k, float(score - add[h]), edit=-h - 1))
    return group


def partition(candidates, n, groups, penalty):
    """Max-sum decoding and sum-product confidence on the same bar graph."""
    incoming = [[] for _ in range(n + 1)]
    outgoing = [[] for _ in range(n + 1)]
    for edge in candidates:
        incoming[edge.right].append(edge)
        outgoing[edge.left].append(edge)
    best = np.full((n + 1, groups), -np.inf)
    alpha = best.copy()
    beta = best.copy()
    beta[-1] = 0.0
    ptr = {}
    switch = penalty * (np.eye(groups) - 1)
    for j in range(1, n + 1):
        for a in incoming[j]:
            i, k = a.left, a.meter
            if i:
                values = best[i] + switch[k]
                g = values.argmax()
                score = a.score + values[g]
                marginal = a.score + np.logaddexp.reduce(alpha[i] + switch[k])
            else:
                g = 0
                score = marginal = a.score
            alpha[j, k] = np.logaddexp(alpha[j, k], marginal)
            if score > best[j, k]:
                best[j, k] = score
                ptr[j, k] = (a, int(g))
    for i in reversed(range(n)):
        for a in outgoing[i]:
            option = beta[a.right, a.meter] + a.score + switch[a.meter]
            beta[i] = np.logaddexp(beta[i], option)
    total = logsumexp(alpha[n])
    boundaries = np.zeros(n)
    for a in candidates:
        first = np.logaddexp.reduce(alpha[a.left] + switch[a.meter]) if a.left else 0
        a.posterior = float(np.exp(first + a.score + beta[a.right, a.meter] - total).clip(0.0, 1.0))
        if not a.partial:
            boundaries[a.left] += a.posterior
    j, k = n, int(best[n].argmax())
    chosen = []
    while j:
        a, k = ptr[j, k]
        chosen.append(a)
        j = a.left
    return chosen[::-1], boundaries.clip(0, 1), float(best[n].max())


def interpret(e, path, *, edits=True):
    n = len(path.frames)
    options = edges(e, path, edits=edits)
    groups = path.policy.meters
    selected, boundary, value = partition(options, n, len(groups), path.policy.switch)
    frames = []
    counts = []
    positions = []
    holds = []
    bars = []
    for edge in selected:
        m = groups[edge.meter]
        pulses = []
        for i in range(edge.left, edge.right):
            if edge.edit > 0 and i == edge.edit:
                continue
            pulses.append(
                (int(path.frames[i]), bool(path.held[i]) or (edge.edit > 0 and i == edge.edit + 1))
            )
            if edge.edit < 0 and i == -edge.edit - 1:
                pulses.append((round((path.frames[i] + path.frames[i + 1]) / 2), False))
        offset = m - len(pulses) if edge.partial else 0
        for j, (f, held) in enumerate(pulses):
            frames.append(f)
            counts.append(m)
            positions.append(j + offset)
            holds.append(held)
        bars.append(
            {
                "start": pulses[0][0] / FPS,
                "beats": int(m),
                "probability": edge.posterior,
                "downbeat": float(boundary[edge.left]),
                "pickup": bool(edge.partial),
                "change": -int(np.sign(edge.edit)),
            }
        )
    result = Path(
        *map(np.array, (frames, counts, positions)), path.utility, np.asarray(holds), path.policy
    )
    return result, bars, value
