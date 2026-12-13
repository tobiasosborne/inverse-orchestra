"""Optimize role evidence and continuation while protecting supported attacks."""

import numpy as np

from orchestra.parts import PARTS

from .candidates import LOW, SOURCE


def path(meta, utility, *, motion, touch, overlap):
    """Best sequence of compatible attacks with an arbitrary break between phrases."""
    # A proposal too weak to recoup even two transition bonuses cannot win.
    rows = np.flatnonzero(utility > -2 * (0.45 * motion + touch))
    if not len(rows):
        return rows
    t, b, p = meta[rows].T
    start = np.searchsorted(t, t - 1.6)
    back = np.full(len(rows), -1)
    value = np.empty(len(rows))
    best = np.empty(len(rows), int)
    for i, lo in enumerate(start):
        j = best[lo - 1] if lo else -1
        score = max(0.0, value[j]) if j >= 0 else 0.0
        if i > lo:
            dt = t[i] - t[lo:i]
            dp = abs(p[i] - p[lo:i])
            gap = t[i] - b[lo:i]
            gain = motion * np.exp(-dt / 1.1) * (np.exp(-dp / 5) - 0.55)
            gain += touch * np.exp(-abs(gap) / 0.1)
            gain -= overlap * np.clip((-gap - 0.04) * 5, 0, 1)
            allowed = dt >= np.where(dp == 0, 0.065, 0.045)
            options = np.where(allowed, value[lo:i] + gain, -np.inf)
            choice = options.argmax()
            if options[choice] > score:
                score = options[choice]
                j = lo + choice
        value[i] = score + utility[rows[i]]
        if score > 0:
            back[i] = j
        best[i] = i if i == 0 or value[i] > value[best[i - 1]] else best[i - 1]
    result = []
    i = best[-1]
    if value[i] > 0:
        while i >= 0:
            result.append(rows[i])
            i = back[i]
    return np.array(result[::-1], int)


def cues(d, k):
    """Own and partner evidence remains distinct from the learned posterior."""
    pitch = d.meta[:, 2]
    base = d.direct[:, 6 + SOURCE.index(LOW[k])]
    # Rows for -12, +12, -24 and +24 semitones.
    bands = d.octave.reshape(len(pitch), 4, d.octave.shape[1] // 4)
    related = bands[:, k, 3 + SOURCE.index(LOW[1 - k])]
    # Average and peak raw timbre over the candidate's views.
    raw = d.detector
    strength = np.maximum(raw[:, 2], d.direct[:, 4])
    vc, db = np.sqrt(raw[:, 10:12] * raw[:, 26:28]).T
    if k == 0:
        timbre = strength * (0.5 * vc + 0.5 * raw[:, 26] + 0.12 * db)
        floor = strength * np.exp(-2 * d.context[:, 2])
        register = np.clip((pitch - 58) / 8, 0, 1)
        return base, related, 0.36 * timbre + 0.04 * floor - 0.045 * register
    timbre = strength * (0.4 * vc + 0.6 * db)
    return base, related, 0.10 * timbre - 0.045 * np.clip((pitch - 42) / 10, 0, 1)


def protect(d, k, chosen, base, partner):
    """Allow chords and keep exposed low notes unless they retrigger a sustain."""
    t, b, p = d.meta.T
    result = np.zeros(len(t), bool)
    result[chosen] = True
    prior = {}
    for i in np.flatnonzero(base > 0):
        repeated = prior.get(p[i], -1) > t[i] + 0.045
        prior[p[i]] = max(prior.get(p[i], -1), b[i])
        if result[i]:
            continue
        a, end = np.searchsorted(t, [t[i] - 0.067, t[i] + 0.067])
        pitches = p[a:end][result[a:end]]
        if p[i] in pitches:
            continue
        solo = d.direct[i, 3] == 1 and d.direct[i, 4] > 0.58 and base[i] >= 0.40
        paired = partner[i] > 0.23 and (k == 1 or p[i] - 12 not in pitches)
        exposed = (
            k == 0 and p[i] < 57 and not repeated and (not len(pitches) or d.context[i, 2] < 0.15)
        )
        result[i] = solo or paired or exposed or base[i] >= (0.60 if k == 0 else 0.40)
    return np.flatnonzero(result)


def select(d, k, posterior, variant):
    base, partner, evidence = cues(d, k)
    if variant == "direct":
        partner = np.zeros_like(partner)
    voice = PARTS[LOW[k]]
    legal = (d.meta[:, 2] >= voice.low) & (d.meta[:, 2] <= voice.high)
    if variant == "direct":
        legal &= abs(d.direct[:, 2]) <= 1
    if k == 0:
        score = 0.40 * posterior + 0.20 * base + 0.06 * partner + evidence
        if variant == "standalone":
            score = 0.67 * posterior + 0.20 * base + 0.08 * partner + evidence
        threshold = np.where(base > 0, 0.20, 0.29)
        continuity = {"motion": 0.13, "touch": 0.05, "overlap": 0.16}
    else:
        score = 0.50 * posterior + 0.20 * base + 0.17 * partner + evidence
        if variant == "standalone":
            score = 0.58 * posterior + 0.20 * base + 0.17 * partner + evidence
        threshold = np.where(base > 0, 0.34, 0.20)
        continuity = {"motion": 0.06, "touch": 0.03, "overlap": 0.13}
    chosen = path(d.meta, np.where(legal, score - threshold, -np.inf), **continuity)
    if variant != "sparse":
        chosen = protect(d, k, chosen, base, partner)
    return chosen, score.clip(0, 1)
