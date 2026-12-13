"""Time mappings and visual evidence for two independently inferred scores."""

from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass(frozen=True)
class Alignment:
    left: np.ndarray
    right: np.ndarray
    similarity: np.ndarray
    offset_baseline: np.ndarray

    @classmethod
    def load(cls, path):
        labels = ("left", "right", "similarity", "offset_baseline")
        with np.load(path, allow_pickle=False) as archive:
            parts = [np.asarray(archive[key], dtype=float) for key in labels]
        result = cls(*parts)
        result.validate()
        return result

    def validate(self):
        arrays = (self.left, self.right, self.similarity, self.offset_baseline)
        size = self.left.size
        if size < 2 or any(a.shape != (size,) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("Alignment channels must have equal, finite one-dimensional shapes")
        if any(float(t[0]) < 0 or np.any(np.diff(t) <= 0) for t in (self.left, self.right)):
            raise ValueError("Alignment times must be nonnegative and strictly increasing")
        if any(np.any((v < 0) | (v > 1)) for v in (self.similarity, self.offset_baseline)):
            raise ValueError("Waveform similarity must be within 0–1")


def original_clock(score):
    tick, seconds = zip(*score.clock, strict=True)
    return {
        "ticks": list(tick),
        "seconds": list(seconds),
        "barTicks": [*(bar.start for bar in score.bars), score.bars[-1].stop],
    }


def audio_coverage(clock, rendered, duration):
    """Return original recording seconds represented in a readback WAV."""
    first, last = rendered["seconds"][0], rendered["seconds"][-1]
    bounds = max(0, first), min(duration, last)
    if bounds[1] <= bounds[0]:
        raise ValueError("The score readback has no covered written time")
    ticks = np.interp(bounds, rendered["seconds"], rendered["ticks"])
    return tuple(map(float, np.interp(ticks, clock["ticks"], clock["seconds"])))


def headroom(alignment, first_bounds, second_bounds):
    """Find the paired part of two source windows on the left recording axis."""
    begin = max(second_bounds[0], float(alignment.right[0]))
    end = min(second_bounds[1], float(alignment.right[-1]))
    if begin >= end:
        raise ValueError("The right source does not overlap the alignment")
    via_right = np.interp([begin, end], alignment.right, alignment.left)
    bounds = max(first_bounds[0], float(via_right[0])), min(first_bounds[1], float(via_right[1]))
    if bounds[1] <= bounds[0]:
        raise ValueError("The two media windows have no paired time")
    return bounds


def bar_phase(clock, seconds):
    """Measure count and fractional phase within the independently written measures."""
    ticks = np.interp(seconds, clock["seconds"], clock["ticks"])
    bar_edges = clock["barTicks"]
    return np.interp(ticks, bar_edges, np.arange(len(bar_edges)))


def _blur(values, radius):
    window = np.ones(2 * radius + 1)
    return np.convolve(values, window, mode="same") / np.convolve(
        np.ones(len(values)), window, mode="same"
    )


def trace(alignment, left, right, known, *, support_window=4.0):
    """Build a compact measure-position trace and time-averaged waveform support."""
    count = max(21, ceil((alignment.left[-1] - alignment.left[0]) / 0.33))
    seconds = np.linspace(alignment.left[0], alignment.left[-1], count + 1)
    seconds = np.unique(np.concatenate((seconds, np.array(known))))
    # Average on an even time grid so the number of DTW knots in a region
    # does not change that region's weight in the visible support.
    uniform = np.linspace(seconds[0], seconds[-1], count + 1)
    radius = min(
        (len(uniform) - 1) // 2,
        max(1, round((support_window / 2) / float(uniform[1] - uniform[0]))),
    )
    match, baseline = (
        np.interp(seconds, uniform, _blur(np.interp(uniform, alignment.left, v), radius))
        for v in (alignment.similarity, alignment.offset_baseline)
    )
    peer = np.interp(seconds, alignment.left, alignment.right)
    delta = bar_phase(right, peer) - bar_phase(left, seconds)
    return {
        "seconds": seconds.tolist(),
        "delta": [
            round(float(d), 4) if known[0] <= t <= known[1] else None
            for t, d in zip(seconds, delta, strict=True)
        ],
        "match": np.round(match, 4).tolist(),
        "offsetBaseline": np.round(baseline, 4).tolist(),
        "supportWindowSeconds": support_window,
    }
