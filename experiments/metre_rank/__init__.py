"""Rank clocks from anonymous performance events, beat logits and optional pulse seed."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiments.conductor import Clock

from .hypotheses import generate

VERSION = "metre-rank/1"


@dataclass(frozen=True)
class Model:
    features: tuple[str, ...]
    weights: np.ndarray
    calibration: np.ndarray | None = None

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            if str(data["format"]) != VERSION:
                raise ValueError("Incompatible clock ranker")
            return cls(tuple(data["features"].tolist()), data["weights"], data["calibration"])

    def values(self, pool):
        if self.features != pool.features or self.weights.shape != (len(pool.features),):
            raise ValueError("Clock ranker and feature definitions disagree")
        return pool.x @ self.weights


@dataclass(frozen=True)
class Reading:
    clock: Clock
    first: float
    margin: float
    confidence: float | None
    terms: dict[str, float]

    def as_dict(self):
        return {
            "clock": self.clock.as_dict(),
            "opening_rest_quarters": self.first,
            "margin": self.margin,
            "confidence": self.confidence,
            "terms": self.terms,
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


def reliability(margin, rank):
    """Two low-dimensional predictors of out-of-work timing success."""
    return np.array([1.0, np.arcsinh(margin), -np.log(rank + 1)])


def select(pool, *, model=None, limit=5):
    if model is None:
        model = Model(pool.features, np.full(len(pool.features), 2.0))
    elif not isinstance(model, Model):
        model = Model.load(model)
    scores = model.values(pool)
    order = winners(scores, pool.distinct(), max(2, limit))
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive number of alternatives")
    result = []
    for j, (i, gap) in enumerate(zip(order, margins(scores, order), strict=True)):
        if j >= limit:
            break
        item = pool.proposals[i]
        clock = replace(item.clock(), score=float(scores[i]))
        terms = dict(zip(pool.features, (pool.x[i] * model.weights).tolist(), strict=True))
        confidence = None
        if model.calibration is not None and j < 5:
            confidence = float(expit(reliability(gap, j) @ model.calibration))
        result.append(Reading(clock, item.first, float(gap), confidence, terms))
    return result


def rank(d, events, *, seed=None, model=None, limit=5):
    """Score one stable-meter passage. All timing observations are in seconds.

    d contains two 50 Hz logit rows under 'beat' and optionally an 'env'
    envelope. Events are acoustic Attack objects or (on, off, pitch[, lane]).
    An optional acoustic Clock adds a pulse path and weak agreement terms.
    Without a fitted Model or .npz path, return uncalibrated rule scores.
    """
    return select(generate(d, events, seed), model=model, limit=limit)
