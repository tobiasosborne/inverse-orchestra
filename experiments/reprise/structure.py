"""Evidence for two renditions of a phrase in an unfolded performance.

A repeat sign and a literal copy of the same bars can sound identical.
Consequently these are navigation suggestions, never automatic deletion
instructions. All indices inside the model start at zero.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from symphony.score import Score


@dataclass(frozen=True)
class Pair:
    first: int
    length: int
    strength: float
    contrast: float
    common: tuple[bool, ...]
    benefit: float

    @property
    def other(self):
        return self.first + self.length

    @property
    def end(self):
        return self.first + 2 * self.length

    @property
    def shared_bars(self):
        return tuple((self.first + i, self.other + i) for i, good in enumerate(self.common) if good)

    def report(self):
        """One-based inclusive player-facing ranges."""
        return {
            "first": [self.first + 1, self.other],
            "second": [self.other + 1, self.end],
            "mean_agreement": self.strength,
            "local_contrast": self.contrast,
            "paired": [[a + 1, b + 1] for a, b in self.shared_bars],
            "unconfirmed": [
                [self.first + i + 1, self.other + i + 1] for i, v in enumerate(self.common) if not v
            ],
        }


def _unit(a):
    view = a.reshape(len(a), -1)
    return view / np.maximum(1e-8, np.linalg.norm(view, axis=1, keepdims=True))


def _images(score):
    # Phase relative to each bar, permitting small quantization disagreements
    # without letting notes in a neighbouring measure vote for this one.
    slots = 24
    on = np.zeros((len(score.bars), slots, 128), np.float32)
    starts = np.fromiter((b.start for b in score.bars), int)
    for n, a in score.rows():
        i = int(np.searchsorted(starts, n.start, side="right")) - 1
        bar = score.bars[i]
        t = slots * (n.start - bar.start) / (bar.stop - bar.start)
        k = int(t)
        on[i, k, a.pitch] += 1 - (t - k)
        on[i, min(k + 1, slots - 1), a.pitch] += t - k
    phase = _unit(gaussian_filter1d(np.sqrt(on), 1, axis=1, mode="constant"))
    pitches = _unit(np.sqrt(on.sum(axis=1)))
    signature = np.array([[b.numerator, b.denominator, b.stop - b.start] for b in score.bars])
    return phase, pitches, signature


def similarity(score: Score, max_period=192):
    """Lag by measure. Storage is bounded by the largest period considered."""
    if type(max_period) is not int or max_period < 1:
        raise ValueError("A positive integer period is required")
    phase, pitch, meter = _images(score)
    n = len(meter)
    out = np.zeros((min(max_period, n - 1) + 1, n), np.float32)
    for lag in range(1, len(out)):

        def dots(x, d=lag):
            return np.einsum("ij,ij->i", x[:-d], x[d:])

        same = (meter[:-lag] == meter[lag:]).all(axis=1)
        out[lag, :-lag] = same * (0.7 * dots(phase) + 0.3 * dots(pitch))
    return np.clip(out, 0, 1)


def _mean(values, width):
    acc = np.r_[0.0, np.cumsum(values, dtype=float)]
    return (acc[width:] - acc[:-width]) / width


def _pairs(sim, min_period, max_period):
    n = sim.shape[1]
    # Compare against a nearby phase, plus shorter ostinato periods. A
    # metronome or repeated bass note is a very poor navigation landmark.
    for d in range(min_period, min(n // 2, max_period) + 1):
        m = n - d
        strength = _mean(sim[d, :m], d)
        rival = np.zeros_like(strength)
        for k in sorted({d - 1, d + 1, 1, 2, 3, 4, d // 2}):
            if k <= 0 or k == d or k >= len(sim):
                continue
            alt = _mean(sim[k, :m], d)
            rival = np.maximum(rival, alt)
        contrast = strength - rival
        enough = _mean(sim[d, :m] >= 0.52, d) >= 0.70
        # A period that closes a third of the remaining disagreement can
        # be informative even when the half-period was a strong phrase.
        distinct = (contrast >= 0.08) & (contrast >= (1 - rival) / 3)
        valid = np.flatnonzero((strength >= 0.63) & distinct & enough)
        for start in valid:
            c = float(contrast[start])
            s = float(strength[start])
            # Reward the length supported by evidence and pay a description
            # cost for each new repeat. The contrast is capped so a genuine
            # repeat with an internal rhythmic ostinato can still be found.
            gain = d * (s - 0.52 + 0.2 * min(c, 0.35)) - 0.55
            if gain > 0:
                yield Pair(
                    int(start),
                    d,
                    s,
                    c,
                    tuple(bool(x) for x in sim[d, start : start + d] >= 0.52),
                    gain,
                )


def discover(score: Score, *, min_period=6, max_period=192):
    """Maximize support for a non-overlapping set of repeat candidates."""
    if (
        type(min_period) is not int
        or type(max_period) is not int
        or not 2 <= min_period <= max_period
    ):
        raise ValueError("Expected integer repeat lengths with 2 <= minimum <= maximum")
    n = len(score.bars)
    if n < min_period * 2:
        return ()
    sim = similarity(score, min(max_period, n // 2) + 1)
    ending = [[] for _ in range(n + 1)]
    for pair in _pairs(sim, min_period, max_period):
        ending[pair.end].append(pair)
    benefit = np.zeros(n + 1)
    last = [None] * (n + 1)
    for end in range(1, n + 1):
        benefit[end] = benefit[end - 1]
        for pair in ending[end]:
            candidate = benefit[pair.first] + pair.benefit
            if candidate > benefit[end] + 1e-7:
                benefit[end] = candidate
                last[end] = pair
    chosen = []
    k = n
    while k:
        v = last[k]
        if v is not None:
            chosen.append(v)
            k = v.first
        else:
            k -= 1
    return tuple(reversed(chosen))
