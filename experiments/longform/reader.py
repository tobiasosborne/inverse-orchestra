"""Read the musical time of a continuous performance without clip metadata."""

from dataclasses import asdict, replace
from itertools import pairwise

import numpy as np
from scipy.special import expit

from experiments.conductor import Clock
from experiments.conductor import infer as conductor
from experiments.conductor.acoustics import FPS, evidence, rows
from experiments.conductor.meters import changing

from .phrases import _fit, reconcile
from .pulses import Path, Settings, follow
from .recurrence import cues, matches
from .tempo import grouping, tempo

# Variations in the degree of trust placed in subdivisions, clear attacks
# and a freely paced cadence. Each competes on the same recorded spans.
BANK = (
    Settings(lock=64, sparse=8),
    Settings(lock=42, sparse=5, bar=3.0, echo=4.5),
    Settings(lock=58, sparse=10, bar=3.0, echo=3.5),
    Settings(lock=24, sparse=4, echo=0, isolated=0, holds=0),
    Settings(lock=0, sparse=6, echo=0, isolated=0, holds=0),
    Settings(lock=56, sparse=14, echo=0, isolated=0, holds=0),
    Settings(lock=64, sparse=7, bar=2.5, echo=2.5, holds=1.5, isolated=0),
    Settings(lock=40, sparse=2, pulse_cost=2.2, echo=2.0, holds=1.4, isolated=0.5),
)


def _trim(notes, beat):
    """Reject detached clusters of very short unmetered bursts at an edge.

    A separation in attack times alone cannot establish an audience break.
    Protect a sustained line and any cluster with credible pulses.
    """
    t, b = notes[:, :2].T
    gaps = np.flatnonzero(t[1:] - np.maximum.accumulate(b)[:-1] > 2.5) + 1
    bounds = np.r_[0, gaps, len(t)]
    if not len(gaps):
        return notes
    core = np.argmax([b[i:j].max() - t[i] for i, j in pairwise(bounds)])
    keep = []
    for k, (i, j) in enumerate(pairwise(bounds)):
        l, r = np.rint([t[i] * FPS, b[i:j].max() * FPS]).astype(int).clip(0, beat.shape[1])
        attacks = np.diff(t[i:j])
        pulses = np.max(expit(beat[0, l:r]), initial=0)
        if (
            k == core
            or pulses >= 0.35
            or np.quantile(b[i:j] - t[i:j], 0.8) > 0.20
            or len(attacks) < 4
            or np.std(attacks) < 0.35 * np.mean(attacks)
        ):
            keep.append(k)
    return notes[bounds[min(keep)] : bounds[max(keep) + 1]]


def signatures(meter, tempo):
    """Expose the unresolved notation scale alongside the metrical pulse."""
    period = np.median(tempo.duration) / FPS
    active = tempo.strength > 0.45
    compound = (tempo.ternary > tempo.binary + 0.18) & active
    simple = (meter, 4)
    other = {2: (2, 2), 3: (3, 8), 4: (2, 2)}[meter]
    dotted = (meter * 3, 8)
    if np.sum(compound) > 0.58 * max(1, np.sum(active)):
        return dotted, simple, other
    if meter == 3 and period < 0.265:
        return other, simple, dotted
    return simple, other, dotted


def _clock(t, n, phase, meter, score, name):
    count = (len(t) - 1 - phase) // n
    unit = (4 * meter[0]) / (meter[1] * n)
    q = np.arange(len(t)) * unit
    bars = (phase + np.arange(count + 1) * n) * unit
    if phase:
        bars = np.r_[0, bars]
    return Clock(t, q, bars, (meter,) * (len(bars) - 1), phase * unit, score, name)


def _change(e, t, steady):
    """Accept a new meter only with repeated, well-supported new boundaries."""
    rival = changing(e, t)
    if rival is None or rival.pickup != steady.pickup:
        return
    lengths = np.diff(rival.bars)[int(bool(rival.pickup)) :]
    splits = np.r_[0, 1 + np.flatnonzero(np.diff(lengths)), len(lengths)]
    if min(np.diff(splits)) < 3:
        return
    v = e.maps[4, e.frame(rival.downbeats)]
    if any(v[a:b].mean() < 0.64 for a, b in pairwise(splits)):
        return
    initial = _fit(e, np.r_[steady.downbeats, steady.times[-1]], 1)
    proposed = _fit(e, np.r_[rival.downbeats, rival.times[-1]], 1)
    if proposed > initial + 0.09:
        return Clock(
            rival.times,
            rival.quarters,
            rival.bars,
            rival.meters,
            rival.pickup,
            steady.score + proposed - initial,
            "meter-change",
        )


def _guide_path(guide, tm, m):
    """Can the independent phase hypothesis meet at the same bar rate?"""
    if len(set(guide.meters)) != 1 or len(guide.downbeats) < 3:
        return
    bar = guide.bars[-1] - guide.bars[-2]
    pulse = bar / m
    if guide.pickup % pulse:
        return
    rate = np.median(np.diff(guide.downbeats)) * FPS / np.median(tm.duration)
    if abs(np.log(rate / m)) > 0.19:
        return
    time = guide.time(np.arange(round(guide.bars[-1] / pulse) + 1) * pulse)
    return Path(time, m, round(guide.pickup / pulse), 0.0)


def _readings(e, tm, beam, m, guide, joined):
    meters = signatures(m, tm)
    if joined and guide.meters[0] != meters[0] and meters[0][1] == 4:
        meters = tuple(dict.fromkeys((guide.meters[0], *meters)))
    preferred = meters[0]
    proposals = []
    for k, (t, phase, value) in enumerate(beam):
        source = f"phrase-{k}"
        for i, meter in enumerate(meters):
            proposals.append(_clock(t, m, phase, meter, value - 0.85 * i, source))
    if not proposals:
        raise ValueError("Not enough pulses to infer a bar")
    t, phase, value = beam[0]
    if preferred == (m, 4):
        varied = _change(e, t, proposals[0])
        if varied is not None:
            proposals.append(varied)
    if phase > 1:
        shortened = np.r_[e.notes[0, 0], t[phase:]]
        if shortened[1] > shortened[0]:
            proposals.append(_clock(shortened, m, 1, preferred, value - 0.65, "held-upbeat"))
    elif phase == 1 and t[1] - t[0] > 1.40 * np.median(np.diff(t)):
        expanded = np.r_[t[0], t[:2].mean(), t[1:]]
        if m > 2:
            proposals.append(_clock(expanded, m, 2, preferred, value - 0.65, "split-upbeat"))
    direct = max(proposals, key=lambda x: x.score)
    # Beat networks often label every secondary accent. If no reliable
    # phrase meetings are possible, prefer the jointly chosen phase unless
    # the complete direct downbeat sequence is particularly clear.
    current = _fit(e, np.r_[direct.downbeats, direct.times[-1]], 1)
    previous = _fit(e, np.r_[guide.downbeats, guide.times[-1]], 1)
    # A large change in the total count is a different meter or pulse
    # scale, not a local correction. Ask for strong, direct support.
    shift = abs(len(direct.meters) - len(guide.meters))
    modest = shift <= max(1, round(0.03 * len(guide.meters)))
    clear = current > 0.90 and current > previous + 0.10
    fallback = not clear and (not joined or not modest or current < previous - 0.07)
    proposals.append(
        replace(guide, score=direct.score + (0.25 if fallback else -1.05), source="joint-guide")
    )
    return sorted(proposals, key=lambda x: -x.score)


def analyze(d, events, limit=8, *, settings=BANK):
    """Return ranked clocks and evidence for the boundaries under dispute."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Expected a positive number of alternatives")
    original = rows(events)
    beat = np.asarray(d["beat"], float)
    if beat.ndim != 2 or beat.shape[0] != 2:
        raise ValueError("Expected two finite 50 Hz logit curves")
    notes = _trim(original, beat)
    e = evidence(d, notes)
    tm = tempo(e)
    meter = grouping(e, tm)[0]
    echoes = matches(e, tm, meter)
    structural = cues(e, tm, meter, echoes)
    guide = conductor(d, notes)
    paths = [follow(e, tm, meter, config, structural) for config in settings]
    guided = _guide_path(guide, tm, meter)
    if guided is not None:
        paths.insert(0, guided)
    beam, segments = reconcile(e, tm, paths, structural, limit=limit)
    if not beam:
        return [guide], {"reason": "insufficient pulse evidence"}
    joined = guided is not None and len(segments) > 1
    choices = _readings(e, tm, beam, meter, guide, joined)[:limit]
    return choices, {
        "start": float(notes[0, 0]),
        "end": float(notes[:, 1].max()),
        "excluded_edge_bursts": len(original) - len(notes),
        "nominal_seconds": float(tm.preferred / FPS),
        "pulse_group": meter,
        "guide_joined": joined,
        "correspondences": len(echoes),
        "stretched": [asdict(x) for x in echoes if x.pulses >= meter * 1.2 and x.confidence >= 0.5],
        "isolated": structural[-1],
        "segments": [asdict(v) for v in segments],
    }
