"""Compete plausible lengths on an immutable metrical grid."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from experiments.values.choices import _neighbors
from symphony.score import PPQ

from .acoustic import SAMPLES, STEP, scale

BINARY = (3, 6, 12, 24, 48, 96, 192)
DOTTED = (9, 18, 36, 72, 144)
THIRDS = (2, 4, 8, 16, 32, 64)
USUAL = tuple(sorted(set(BINARY + DOTTED + THIRDS + tuple(range(24, 193, 12)))))


@dataclass(frozen=True)
class Alternatives:
    start: np.ndarray
    index: np.ndarray
    first: np.ndarray
    length: np.ndarray
    features: dict
    contact: np.ndarray
    interval: np.ndarray
    short: np.ndarray
    neighbors: tuple

    def choose(self, scores):
        best = np.maximum.reduceat(scores, self.first)
        selected = np.flatnonzero(scores == best[self.index])
        return self.length[selected[np.r_[True, np.diff(self.index[selected]) != 0]]]

    def matrix(self, names):
        return np.column_stack([self.features[k] for k in names]).astype(np.float32)


def cohort(starts, chair, earlier, later, after, duty, contact):
    """Estimate the articulation of similar intervals surrounding each note."""
    order = np.argsort(starts)
    times = starts[order]
    lo, hi = np.searchsorted(times, starts + np.array([[-12], [12]]) * PPQ)
    med, short, overlap, repetition = np.zeros((4, len(starts)))
    neighbors = []
    for i, (l, h) in enumerate(zip(lo, hi, strict=True)):
        where = order[l:h]
        part = where[chair[where] == chair[i]]
        overlap[i] = 1 - len(np.unique(starts[part])) / len(part)
        # Give nearby repetitions in the same part and parallel attacks
        # on other staves a vote when both spacing and contact agree.
        j = where[(later[i] > 0) & (later[where] == later[i]) & (where != i)]
        same_shape = (0.4 + 0.6 * (earlier[i] == earlier[j])) * (0.4 + 0.6 * (after[i] == after[j]))
        part_match = chair[i] == chair[j]
        voice = part_match * np.exp(-abs(starts[i] - starts[j]) / (7.5 * PPQ)) * same_shape
        parallel = (starts[i] == starts[j]) * np.where(part_match, 0.5, 1.0)
        similar_length = np.exp(-3 * abs(np.log((contact[i] + 0.04) / (contact[j] + 0.04))))
        w = (voice + parallel) * similar_length
        valid = w > 0.04
        neighbors.append((j[valid], w[valid] / (0.5 + w[valid].sum())))
        if later[i] <= 0:
            med[i] = 1.0
            continue

        def similar(ids, i=i):
            return ids[(ids != i) & (later[ids] == later[i])]

        peers = similar(part)
        if len(peers) < 3:
            peers = similar(where)
        if not len(peers):
            med[i] = 0.9
            continue
        same = peers[(earlier[peers] == earlier[i]) & (after[peers] == after[i])]
        repetition[i] = min(1, len(same) / 4)
        if len(same) >= 3:
            peers = same
        med[i] = np.median(duty[peers])
        short[i] = (duty[peers] < 0.64).mean()
    return med, short, overlap, repetition, tuple(neighbors)


def wave_features(curves, i, duration, contact):
    """Probe the measured decay at the proposed release and its neighborhood."""
    if curves.shape != (len(contact), SAMPLES) or not np.isfinite(curves).all():
        raise ValueError("Invalid pitch decay profiles")
    unit = scale(contact)
    step = unit[i] * STEP

    def at(seconds):
        index = np.rint(seconds / step).astype(int).clip(0, SAMPLES - 1)
        return curves[i, index]

    inside = at(0.80 * duration)
    edge = at(duration)
    outside = at(1.12 * duration + 0.04)
    area = (np.clip(curves - 0.15, 0, 0.8).sum(axis=1) / 0.8 * STEP) * unit
    return {
        "wave_inside": inside,
        "wave_edge": edge,
        "wave_after": outside,
        "wave_drop": inside - outside,
        "wave_end": at(0.94 * duration) - at(duration + 0.06),
        "wave_middle": at(0.54 * duration),
        "wave_ratio": np.clip(np.log((area[i] + 0.04) / (duration + 0.04)), -2, 2),
        "wave_distance": np.minimum(abs(np.log((area[i] + 0.04) / (duration + 0.04))), 2.0),
        "wave_below": (area[i] < 0.7 * duration),
        "wave_above": (area[i] > 1.15 * duration),
    }


def options(score):
    """Include conventional values, actual neighboring intervals and long ties."""
    starts = np.array([n.start for n in score.notes], int)
    original = np.array([n.stop - n.start for n in score.notes])
    contact = np.array([a.end - a.start for _, a in score.rows()])
    begin = score.time(starts)
    x, t = np.array(score.clock).T
    edges = np.array([0] + [b.stop for b in score.bars])
    phase = starts - edges[np.searchsorted(edges, starts, side="right") - 1]
    phase[starts < edges[1]] += score.bars[0].full - edges[1]
    prev, nxt, after, limit = _neighbors(score, starts)
    chair = np.array([a.chair.code for _, a in score.rows()])
    end = np.interp(begin + contact, t, x)
    last = np.searchsorted(edges, end)
    raw = np.column_stack(
        [
            np.broadcast_to(USUAL, (len(starts), len(USUAL))),
            original,
            limit,
            nxt,
            prev,
            edges[last] - starts,
            edges[last - 1] - starts,
            np.rint((end - starts) / PPQ).astype(int) * PPQ,
        ]
    )
    raw.sort(axis=1)
    valid = (raw > 0) & (raw <= limit[:, None]) & (np.diff(raw, axis=1, prepend=0) != 0)
    i = np.nonzero(valid)[0]
    first = np.flatnonzero(np.r_[True, np.diff(i) != 0])
    d = raw[valid]
    stop = starts[i] + d
    duration = score.time(stop) - begin[i]
    interval = score.time(starts + np.maximum(0, nxt)) - begin
    duty = np.minimum(1.3, contact / np.maximum(interval, 0.01))
    med, short, dense, repeat, neighbors = cohort(starts, chair, prev, nxt, after, duty, contact)
    ratio = np.log((contact[i] + 0.035) / (duration + 0.035)).clip(-2.5, 2.5)
    connected = d == nxt[i]
    half = 2 * d == nxt[i]
    rest = nxt[i] - d
    through = (nxt[i] > 0) & (rest < 0)
    simple = np.isin(d, BINARY)
    dotted = np.isin(d, DOTTED)
    triple = np.isin(d, THIRDS)
    onset = phase[i]
    beat = (onset + d) % PPQ == 0
    bars = np.isin(stop, edges)
    repeated = (prev[i] == nxt[i]) | (after[i] == nxt[i])
    occupancy = Counter(starts)
    endings = Counter(zip(starts, nxt, strict=True))
    arrivals = np.array([occupancy[k] for k in stop])
    peers = np.array([endings[k, h] for k, h in zip(starts[i], d, strict=True)]) - connected
    # The occupancy measure makes overlapping successors weaker evidence
    # in a chordal staff than in an observed single line.
    regular = 1 - dense[i]
    features = {
        "simple": simple,
        "dotted": dotted,
        "triplet": triple,
        "aligned": onset % d == 0,
        "subdivision": (onset + d) % (PPQ // 2) == 0,
        "beat": beat,
        "bar": bars,
        "whole_bar": bars & (onset == 0),
        "long": d >= 2 * PPQ,
        "very_short": d < 6,
        "contact_error": abs(ratio),
        "contact_longer": np.maximum(0, ratio),
        "overrun": ratio > 0.13,
        "touch": np.exp(-0.5 * ((duration - contact[i]) / (0.025 + 0.1 * duration)) ** 2),
        "quarter": d == PPQ,
        "next": connected,
        "next_regular": connected * regular,
        "half": half,
        "weak_half": half & (duty[i] > 0.7),
        "through": through,
        "through_dense": through * dense[i],
        "explicit_rest": np.isin(rest, BINARY + DOTTED + THIRDS),
        "beat_rest": (rest > 0) & beat,
        "previous": d == prev[i],
        "after": d == after[i],
        "repeat_full": repeated & connected,
        "repeat_half": repeated & half,
        "line_full": connected * med[i],
        "line_half": half * med[i],
        "short_phrase": short[i] * half,
        "full_phrase": short[i] * connected,
        "pattern": repeat[i] * connected,
        "arrivals": np.log1p(arrivals),
        "parallel": np.log1p(peers),
        "original": d == original[i],
    }
    short_contact = (duty > 0.18) & (duty < 0.69) & (med < 0.69)
    return Alternatives(starts, i, first, d, features, contact, interval, short_contact, neighbors)


def acoustic(bank, score, curves):
    t = score.time(bank.start[bank.index] + bank.length) - score.time(bank.start)[bank.index]
    return wave_features(curves, bank.index, t, bank.contact)
