"""A performance time map in seconds and written quarter notes."""

from dataclasses import dataclass

import numpy as np


def interpolate(x, xp, fp):
    """Continue at the adjacent tempo beyond either end of the map."""
    x = np.asarray(x, dtype=float)
    y = np.interp(x, xp, fp)
    y += np.minimum(0, x - xp[0]) * ((fp[1] - fp[0]) / (xp[1] - xp[0]))
    y += np.maximum(0, x - xp[-1]) * ((fp[-1] - fp[-2]) / (xp[-1] - xp[-2]))
    return y


def beat_size(meter):
    """The conventional beat in quarter notes, dotted in compound time."""
    n, d = meter
    return (12 if n >= 6 and n % 3 == 0 else 4) / d


@dataclass(frozen=True)
class Clock:
    """A candidate reading. Scores are ranking values within one performance.

    All bar edges, including zero and the written end, are in quarter notes.
    The two knot arrays have the same endpoints as the bars. Intermediate
    knots follow the heard pulse, which need not be the printed beat.
    """

    times: np.ndarray
    quarters: np.ndarray
    bars: np.ndarray
    meters: tuple[tuple[int, int], ...]
    pickup: float = 0.0
    score: float = 0.0
    source: str = ""

    def __post_init__(self):
        if len(self.times) != len(self.quarters) or len(self.bars) != len(self.meters) + 1:
            raise ValueError("Inconsistent clock dimensions")
        for a in self.times, self.quarters, self.bars:
            if a.ndim != 1 or len(a) < 2 or not (np.all(np.isfinite(a)) and np.all(np.diff(a) > 0)):
                raise ValueError("Clock coordinates must be finite and strictly increasing")
        if self.bars[0] != 0 or self.quarters[0] != 0 or self.bars[-1] != self.quarters[-1]:
            raise ValueError("Pulse map and bars must cover the same written span")
        lengths = np.array([4 * a / b for a, b in self.meters])
        if self.pickup:
            if not 0 < self.pickup < lengths[0]:
                raise ValueError("Expected a partial opening measure")
            lengths[0] = self.pickup
        if not np.allclose(np.diff(self.bars), lengths, rtol=0, atol=1e-8):
            raise ValueError("Measure lengths disagree with signatures")

    def time(self, quarters):
        return interpolate(quarters, self.quarters, self.times)

    def position(self, seconds):
        return interpolate(seconds, self.times, self.quarters)

    @property
    def downbeats(self):
        return self.time(self.bars[int(bool(self.pickup)) : -1])

    @property
    def beats(self):
        points = []
        for j, meter in enumerate(self.meters):
            a, b = self.bars[j : j + 2]
            step = beat_size(meter)
            points.extend(np.arange(b - step, a - 1e-7, -step)[::-1])
        return self.time(points)

    def as_dict(self):
        return {
            "times": self.times.tolist(),
            "quarters": self.quarters.tolist(),
            "bars": self.bars.tolist(),
            "meters": [list(m) for m in self.meters],
            "pickup": float(self.pickup),
            "score": float(self.score),
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            np.asarray(d["times"], float),
            np.asarray(d["quarters"], float),
            np.asarray(d["bars"], float),
            tuple(tuple(m) for m in d["meters"]),
            float(d["pickup"]),
            float(d["score"]),
            d["source"],
        )
