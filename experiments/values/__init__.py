"""Revise written rhythm only. No corpora or reference data enter this module."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from symphony.score import Score, Written

from .choices import options
from .pulse import subdivision


def _write(score, starts, lengths):
    voices = defaultdict(list)
    spans = {}
    written = []
    order = np.lexsort((lengths, starts))
    duration = score.time(starts + lengths) - score.time(starts)
    for j in order:
        index = score.notes[j].attack
        attack = score.attacks[index]
        start, stop = int(starts[j]), int(starts[j] + lengths[j])
        key = attack.chair, start, stop
        if key not in spans:
            busy = voices[attack.chair]
            voice = next((v for v, end in enumerate(busy) if end <= start), len(busy))
            if voice == len(busy):
                busy.append(stop)
            else:
                busy[voice] = stop
            spans[key] = voice + 1
        detached = bool(lengths[j] >= 6 and attack.end - attack.start < 0.48 * duration[j])
        written.append(Written(index, start, stop, spans[key], detached))
    return replace(score, notes=tuple(sorted(written, key=lambda n: (n.start, n.attack))))


def revise(score: Score, model=None, *, move=True) -> Score:
    """Preserve bars, clock and every attack, retaining the original desk.

    Passing move=False isolates duration recovery on the supplied onsets.
    """
    if not score.notes:
        return score
    starts, unit = subdivision(score, move)
    bank = options(score, starts, unit)
    weights = (
        model
        if model is not None
        else {
            "release": -3.0,
            "simple": 1.2,
            "aligned": 0.3,
            "next": 1.0,
            "repeat": 4.0,
            "other_ends": 1.0,
        }
    )
    if unknown := weights.keys() - set(bank.names):
        raise ValueError(f"Unknown value features {unknown}")
    coefficients = np.array([weights.get(name, 0.0) for name in bank.names], float)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("Nonfinite value weight")
    values = bank.features @ coefficients
    return _write(score, starts, bank.choose(values))
