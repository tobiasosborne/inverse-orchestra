"""Rank printed units conditional on a supplied pulse map and bar grouping."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.special import softmax

from experiments.conductor import Clock

from .features import describe, rows

DEFAULT = Path("runs/denomination/model.npz")
COUNTS = (2, 3, 4, 6, 9, 12)
UNITS = (2, 4, 8, 16)
POWERS = (1, *UNITS, 32)


@dataclass(frozen=True)
class Prediction:
    numerator: int | None
    probabilities: dict[int, float]
    prior: dict[int, float]
    candidates: tuple[int, ...]
    reason: str

    @property
    def choice(self):
        return self.candidates[0] if len(self.candidates) == 1 else None

    def as_dict(self):
        return {**asdict(self), "choice": self.choice}


def design(x, center, scale):
    z = ((x - center) / scale).clip(-2.5, 2.5)
    return np.column_stack((np.full(len(z), 4.0), z))


@dataclass(frozen=True)
class Model:
    prior: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    threshold: np.ndarray

    @classmethod
    def load(cls, path=DEFAULT):
        if isinstance(path, cls):
            return path
        with np.load(path, allow_pickle=False) as data:
            if str(data["format"]) != "denomination-v1":
                raise ValueError("Unknown denomination prior")
            return cls(**{k: data[k] for k in cls.__annotations__})

    def distribution(self, group, x):
        z = design(x, self.center[group], self.scale[group])
        return softmax(np.log(self.prior[group]) + z @ self.weights[group], axis=1)

    def predict(self, n, notes, length):
        if n not in COUNTS:
            return Prediction(n, {}, {}, UNITS, "unsupported numerator")
        i = COUNTS.index(n)
        base = dict(zip(UNITS, self.prior[i].tolist()))
        if length < 8 * n or len(notes) < 24 or np.ptp(notes[:, 0]) < 4 * n:
            return Prediction(n, base, base, UNITS, "insufficient observations")
        x = describe(notes, length)
        p = self.distribution(i, x[None, :])[0]
        ranked = np.argsort(-p, kind="stable")
        # Always include the maximum. Widen a low-confidence singleton to
        # include the runner-up even when the calibration set is easy.
        floor = min(self.threshold[i], p[ranked[0 if p.max() >= 0.90 else 1]])
        chosen = tuple(UNITS[j] for j in ranked if p[j] >= floor)
        reason = "singleton" if len(chosen) == 1 else "ambiguous"
        if abs(x[0] - self.center[i, 0]) > 3 * self.scale[i, 0]:
            chosen, reason = UNITS, "unfamiliar attack density"
        return Prediction(n, dict(zip(UNITS, p.tolist())), base, chosen, reason)


def _path(clock, events):
    if isinstance(clock, Clock):
        if events is None:
            raise ValueError("Supply anonymous acoustic events with a Clock")
        return clock.times, clock.quarters, clock.bars, clock.meters, rows(events)
    from symphony.score import PPQ, Score

    if not isinstance(clock, Score) or events is not None:
        raise ValueError("Expected a Clock and events, or a Score alone")
    ticks, times = np.asarray(clock.clock).T
    edges = np.array([0] + [bar.stop for bar in clock.bars]) / PPQ
    return times, ticks / PPQ, edges, tuple(b.meter for b in clock.bars), rows(clock.attacks)


def segments(clock, events=None, *, model=DEFAULT):
    """Yield (first_bar, stop_bar, prediction) for each constant-meter run.

    Bar indices are zero-based and stop is exclusive. No note positions, player
    IDs, model scores or source labels are read. Edges with partial bars are
    dropped, including a pickup. Counts are normalized *before* interpolation.
    """
    t, q, bars, meters, heard = _path(clock, events)
    prior = Model.load(model)
    first = 0
    while first < len(meters):
        n, d = meters[first]
        stop = first + 1
        while stop < len(meters) and meters[stop] == (n, d):
            stop += 1
        if d not in POWERS or n <= 0:
            raise ValueError("Invalid input signature")
        start, end = bars[first], bars[stop]
        if (bars[first + 1] - start) * d / 4 < n - 1e-8:
            start = bars[first + 1]
        if (end - bars[stop - 1]) * d / 4 < n - 1e-8:
            end = bars[stop - 1]
        length = max(0, round((end - start) * d / 4))
        left, right = np.interp([start, end], q, t)
        notes = heard[(heard[:, 0] >= left) & (heard[:, 0] < right)]
        notes[:, :2] = np.interp(notes[:, :2], t, (q - start) * d / 4).clip(0, length)
        yield first, stop, prior.predict(int(n), notes, length)
        first = stop


def infer(clock, events=None, *, model=DEFAULT):
    """Use a conductor Clock + (start seconds, end seconds, MIDI), or a Score."""
    result = list(segments(clock, events, model=model))
    if len(result) != 1:
        return Prediction(None, {}, {}, UNITS, "mixed meters, use segments")
    return result[0][2]


def rescale(clock, denominator):
    """Rewrite a constant-meter Clock exactly, keeping every physical anchor."""
    if not isinstance(clock, Clock) or len(set(clock.meters)) != 1:
        raise ValueError("Expected a single-meter conductor Clock")
    n, d = clock.meters[0]
    if type(denominator) is not int or denominator not in POWERS or d not in POWERS:
        raise ValueError("Expected power-of-two units in the range 1 to 32")
    factor = d / denominator
    return replace(
        clock,
        quarters=clock.quarters * factor,
        bars=clock.bars * factor,
        meters=((n, denominator),) * len(clock.meters),
        pickup=clock.pickup * factor,
    )
