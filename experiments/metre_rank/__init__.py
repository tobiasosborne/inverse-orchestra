"""Rank clocks from anonymous performance events, beat logits and optional pulse seed."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from experiments.chamber_meter.timing import refine_timing
from experiments.conductor import Clock

from .hypotheses import generate
from .pauses import Pause, pause_edits, repair

VERSION = "metre-rank/3"


@dataclass(frozen=True)
class Model:
    features: tuple[str, ...]
    weights: np.ndarray
    calibration: np.ndarray | None = None

    def __post_init__(self):
        if self.weights.shape != (len(self.features),) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid clock ranker weights")
        if self.calibration is not None:
            data = self.calibration
            if (
                data.ndim != 2
                or data.shape[1] != 3
                or not np.isfinite(data).all()
                or np.any((data < 0) | (data > 1))
            ):
                raise ValueError("Invalid calibration table")

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if str(data["format"]) != VERSION:
                raise ValueError("Incompatible clock ranker")
            return cls(tuple(data["features"].tolist()), data["weights"], data["calibration"])

    def values(self, pool):
        if self.features != pool.features:
            raise ValueError("Clock ranker and feature definitions disagree")
        return pool.x @ self.weights


@dataclass(frozen=True)
class Reading:
    clock: Clock
    first: float
    margin: float
    confidence: float | None
    terms: dict[str, float]
    confidence_interval: tuple[float, float] | None
    pauses: tuple[Pause, ...]

    def as_dict(self):
        return {
            "clock": self.clock.as_dict(),
            "opening_rest_quarters": self.first,
            "margin": self.margin,
            "confidence": self.confidence,
            "terms": self.terms,
            "confidence_interval": self.confidence_interval,
            "pauses": [asdict(edit) for edit in self.pauses],
        }


def winners(scores, classes, limit):
    """Suppress competing tempo warps of substantially the same written choice."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("Expected a positive number of alternatives")
    seen, order = set(), []
    for i in np.argsort(-scores, kind="stable"):
        if not np.isfinite(scores[i]):
            continue
        if classes[i] not in seen:
            order.append(int(i))
            seen.add(classes[i])
            if len(order) == limit:
                break
    return order


def margins(scores, order):
    """Top versus runner-up, then each other reading versus the top."""
    if len(order) < 2:
        return np.zeros(len(order))
    return scores[order] - scores[[order[1]] + [order[0]] * (len(order) - 1)]


def adjust(clock, pool, *, pauses=True, timing=True):
    """Check pulse counts over a rest, then align nearby attacks by at most 45 ms."""
    edits = pause_edits(clock, pool.notes, pool.pairs) if pauses else ()
    corrected = repair(clock, edits)
    if timing:
        refined = refine_timing(corrected, pool.notes)
        if refined is not None:
            corrected = replace(refined, score=clock.score)
    return corrected, edits


def select(pool, *, model=None, limit=5):
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive number of alternatives")
    if model is None:
        model = Model(pool.features, np.full(len(pool.features), 2.0))
    elif not isinstance(model, Model):
        model = Model.load(model)
    scores = model.values(pool)
    order = winners(scores, pool.distinct(), max(2, limit))
    result = []
    for j, (i, gap) in enumerate(zip(order, margins(scores, order), strict=True)):
        if j >= limit:
            break
        item = pool.proposals[i]
        clock = replace(item.clock(), score=float(scores[i]))
        terms = dict(zip(pool.features, (pool.x[i] * model.weights).tolist(), strict=True))
        confidence, interval = None, None
        if model.calibration is not None and j < len(model.calibration):
            confidence, low, high = model.calibration[j].tolist()
            interval = (low, high)
        corrected, pauses = adjust(clock, pool)
        result.append(
            Reading(corrected, item.first, float(gap), confidence, terms, interval, pauses)
        )
    return result


def rank(d, events, *, seed=None, model=None, limit=5):
    """Score one stable-meter passage. All timing observations are in seconds.

    d contains two 50 Hz logit rows under 'beat' and optionally an 'env'
    envelope. Events are acoustic Attack objects or (on, off, pitch[, lane]).
    An optional acoustic Clock adds a pulse path and agreement terms.
    Confidence is historical timing success at this rank, pooled across
    other works. The score margin is a separate, uncalibrated preference.
    Without a fitted Model or .npz path, return uncalibrated rule scores.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive number of alternatives")
    return select(generate(d, events, seed), model=model, limit=limit)
