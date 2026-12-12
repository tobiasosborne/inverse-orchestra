"""Read an ensemble score clock from anonymous onset and pulse evidence."""

from dataclasses import replace

import numpy as np

from experiments.conductor import Clock
from experiments.conductor.acoustics import evidence as acoustic_evidence
from experiments.conductor.reader import pool, prior
from symphony.score import PPQ

from .continuity import repair_pulse_octave
from .evidence import prepare
from .pauses import pause_readings
from .timing import refine_timing
from .variants import equivalent_meter, pair_bars


def _notation_prior(f):
    n, d = int(f["numerator"]), int(f["denominator"])
    duple_equivalent = d == 2 and n in (2, 3)
    fast_triple = d == 8 and n == 3
    # Keep short measures when both the quarter-level pulse and the
    # downbeat sequence are directly supported rather than inferred.
    short_evidence = min(f["beat_precision"], f["down_fit"])
    return (
        0.46 * (d == 4)
        + 0.24 * (n == 4 and d == 4)
        - 0.50 * duple_equivalent
        - 0.67 * fast_triple
        + 0.66 * (n == 2 and d == 4) * np.clip((short_evidence - 0.76) / 0.20, 0, 1)
        - 0.18 * np.clip(abs(np.log(f["bar_seconds"] / 1.7)), 0, 1.5)
    )


def _rank(f, base, source):
    # The heard pulse may be every half-note or one beat per fast bar.
    # Weigh the chord and lower-register accents when a conventional written
    # beat sits below the detector's pulse, and retain viable alternatives.
    if source == "faster":
        base = prior(f)
    return (
        base
        - 0.74 * f["beat_fit"]
        - 0.64 * f["rule"]
        - 1.20 * max(0.0, np.log(f["quarter_seconds"] / 0.95))
        + 1.15 * f["quarter_1"]
        - 0.24 * f["change"]
        + _notation_prior(f)
        + 0.24 * f["on_half"]
        + 0.33 * f["bass_half"]
    )


def _complete_opening(clock):
    """Move the origin back to the full written bar without moving an attack."""
    if not clock.pickup:
        return None
    n, d = clock.meters[0]
    shift = 4 * n / d - clock.pickup
    dt = np.diff(clock.times) / np.diff(clock.quarters)
    start = clock.times[0] - shift * np.median(dt[: min(len(dt), 5)])
    if start < -0.07:
        return None
    return Clock(
        np.r_[start, clock.times],
        np.r_[0.0, clock.quarters + shift],
        np.r_[0.0, clock.bars[1:] + shift],
        clock.meters,
        score=clock.score + 0.64,
        source=clock.source + "/full-opening",
    )


def _select(candidates, limit):
    seen, selected = set(), []
    for c in sorted(candidates, key=lambda x: -x.score):
        if not np.allclose(c.bars * PPQ, np.rint(c.bars * PPQ), rtol=0, atol=1e-8):
            continue
        key = c.meters, c.pickup
        if key in seen:
            continue
        seen.add(key)
        selected.append(c)
        if len(selected) == limit:
            break
    return selected


def alternatives(d, events, limit=8):
    """Return ranked clocks with realizable quarter-note measure boundaries."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive number of alternatives")
    acoustic, notes, boundary = prepare(d, events)
    bank, names, matrix, ranking = pool(acoustic, notes)
    evidence_maps = acoustic_evidence(acoustic, notes)
    candidates = []
    for clock, row, base in zip(bank, matrix, ranking, strict=True):
        features = dict(zip(names, row, strict=True))
        score = _rank(features, base, clock.source)
        prefix = "chamber/after-cue/" if boundary else "chamber/"
        c = replace(clock, score=float(score), source=prefix + clock.source)
        rivals = [c]
        equivalent = equivalent_meter(c)
        if equivalent is not None:
            rivals.append(equivalent)
        grouped = pair_bars(c, evidence_maps)
        if grouped is not None:
            rivals.append(grouped)
        for item in rivals:
            candidates.append(item)
            opening = _complete_opening(item)
            if opening is not None:
                candidates.append(opening)
    for seed in _select(candidates, 8):
        recovered = repair_pulse_octave(seed, evidence_maps)
        if recovered is not None:
            candidates.append(recovered)
    for seed in _select(candidates, 8):
        candidates.extend(pause_readings(seed, evidence_maps))
    for seed in _select(candidates, 8):
        refined = refine_timing(seed, notes)
        if refined is not None:
            candidates.append(refined)
    return _select(candidates, limit)


def infer(d, events) -> Clock:
    """Infer written bars and a monotonic performance map from audio evidence."""
    return alternatives(d, events, limit=1)[0]


__all__ = ["alternatives", "infer"]
