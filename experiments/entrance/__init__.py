"""Rank elapsed-score clocks using anonymous attacks and 50 Hz observations."""

from dataclasses import asdict, dataclass

import numpy as np

from experiments.conductor import Clock

from .observations import observations, rows
from .opening import locate, origin
from .units import unit_scores


@dataclass(frozen=True)
class Reading:
    clock: Clock
    scale: float
    origin: float
    score: float
    reason: str

    def as_dict(self):
        return {
            "scale": self.scale,
            "origin_seed_quarters": self.origin,
            "score": self.score,
            "reason": self.reason,
            "clock": self.clock.as_dict(),
        }


def _meter(meter, rate):
    n, d = meter
    if rate == 1:
        return meter
    if rate == 0.5:
        if n >= 4 and n % 2 == 0 and d == 4:
            return n // 2, d
        return n, d * 2
    if rate == 2:
        return (n, d // 2) if d > 1 else (n * 2, d)
    if rate == 2 / 3 and n % 3 == 0 and d >= 2:
        return n // 3, d // 2
    raise ValueError("Scale is incompatible with measure boundaries")


def transform(seed, scale, cut=0.0, head=None):
    """Change written units and elapsed origin while retaining the later bar times."""
    if cut == 0 and scale == 1:
        return seed
    if not np.isfinite(cut) or cut >= seed.bars[-1]:
        raise ValueError("Elapsed origin lies beyond the end of the clock")
    mask = seed.bars[1:] > cut + 1e-8
    edges = (seed.bars[1:][mask] - cut) * scale
    meters = [_meter(m, scale) for m, k in zip(seed.meters, mask, strict=True) if k]
    n, d = meters[0]
    width = 4 * n / d
    if edges[0] > width + 1e-8:
        preceding = np.arange(edges[0] - width, 1e-8, -width)[::-1]
        edges = np.r_[preceding, edges]
        meters = [meters[0]] * len(preceding) + meters
    bars = np.r_[0.0, edges]
    pickup = float(edges[0]) if edges[0] < width - 1e-8 else 0.0
    points = np.r_[cut, seed.quarters[seed.quarters > cut + 1e-8]]
    times = seed.time(points)
    if head is not None and cut != 0 and abs(head.first - cut) > 0.08:
        # Stretch only the prefix up to the final matched group. In the
        # absence of a match, reanchor at the next complete count.
        at = head.join if head.join > max(head.first, cut) + 0.25 else max(head.first, cut) + 1
        at = min(at, seed.quarters[-1])
        anchor = seed.time(at)
        if anchor > head.seconds and anchor > times[0]:
            times += np.maximum(0, (anchor - times) / (anchor - times[0])) * (
                head.seconds - times[0]
            )
    return Clock(times, (points - cut) * scale, bars, tuple(meters), pickup, source="entrance")


def analyze(d, events, *, seed):
    notes = rows(events)
    groups, peaks = observations(d, notes)
    head = locate(seed, groups)
    offset = origin(seed, head)
    rates, signals = unit_scores(seed, notes, groups, peaks)
    choices = {}
    for rate, score in rates.items():
        for cut, kind, cost in (
            (offset, "preferred", 0.0),
            (head.trim, "first", 0.10),
            (0.0, "retained", 0.16),
        ):
            key = rate, cut
            if key not in choices:
                clock = transform(seed, rate, cut, head)
                choices[key] = Reading(clock, rate, cut, score - cost, kind)
    ordered = sorted(choices.values(), key=lambda r: -r.score)
    return ordered, {"head": asdict(head), "signals": signals}, head


def rank(d, events, *, seed, limit=5):
    """Return clocks in order. Each origin is measured in the input clock's quarters."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Expected a positive limit")
    return analyze(d, events, seed=seed)[0][:limit]
