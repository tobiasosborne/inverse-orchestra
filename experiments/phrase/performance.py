"""Generate paired realizations without changing the note bodies or piano."""

import numpy as np
from scipy.signal import fftconvolve, sosfiltfilt

from experiments.bow.transitions import (
    HALF,
    HIGH,
    OFFSETS,
    RATE,
    TIMES,
    db,
    eligible,
    estimate,
    features,
    line,
    windows,
)

from .dynamics import project, variations

SEED = 421
DRAWS = 12
ARMS = ("context", "independent", "phrase")


def gaussian(samples):
    """Same 5 ms smoothing with endpoint extension as the earlier bow model."""
    sigma = 0.005 * RATE
    radius = int(4 * sigma + 0.5)
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    extended = np.pad(samples, ((0, 0), (radius, radius)), mode="edge")
    return fftconvolve(extended, (kernel / kernel.sum())[None, :], mode="valid", axes=1)


def interpolate(values, t):
    j = np.interp(t, TIMES, np.arange(len(TIMES)))
    base = np.minimum(j.astype(int), len(TIMES) - 2)
    return values[:, base] + (j - base) * (values[:, base + 1] - values[:, base])


def exchange(x, center, signals, shapes, width):
    """The original bridge evaluated for many trajectories at once."""
    u = np.arange(-width, width)
    t = u / RATE
    local = x[center + u]
    phase = interpolate(shapes[:, 2], t) * np.pi / 2
    new = np.cos(phase) * signals[0] + np.sin(phase) * signals[1]
    anchors = windows(x, np.array([center / RATE]))[0]
    target = line(db(anchors))[None, :] + shapes[:, 0]
    tint = 10 ** (interpolate(shapes[:, 1], t) / 20) - 1.0
    new += sosfiltfilt(HIGH, new, axis=1) * tint
    energy = np.maximum(0.0, gaussian(new**2))
    gain = 10 ** (interpolate(target, t) / 20) / np.sqrt(energy + 1e-9)
    new *= np.minimum(gain, 4.0)
    weight = np.sin(0.5 * np.pi * np.clip((1 - np.abs(u) / width) / 0.48, 0, 1)) ** 2
    return local + (new - local) * weight


def level_curves(wave, centers):
    """Fast exact RMS windows on a realized dry waveform for forecasting metrics."""
    if len(centers) and (
        min(centers) + OFFSETS[0] < HALF or max(centers) + OFFSETS[-1] + HALF > len(wave)
    ):
        raise ValueError("Incomplete transition flanks")
    cumulative = np.r_[0.0, np.cumsum(np.square(wave, dtype=float))]
    offsets = centers[:, None] + OFFSETS
    energy = (cumulative[offsets + HALF] - cumulative[offsets - HALF]) / (2 * HALF)
    levels = 10 * np.log10(1e-14 + np.maximum(energy, 0))
    return levels - line(levels)


def render(
    player,
    notes,
    trace,
    count,
    joined,
    dynamics,
    *,
    draws=DRAWS,
    strength=1.0,
    seed=SEED,
    limit=None,
):
    if len(notes) != len(trace) or draws < 1:
        raise ValueError("Invalid controls or draw count")
    rng = np.random.default_rng(300)
    # The seed for each new realization is separate from the carrier RNG.
    previous = None
    carriers = []
    starts = []
    base = np.zeros(count)
    for note in trace:
        start = round(note["start"] * RATE)
        tone, _ = player.bow(note, previous, rng, capture=carriers)
        base[start : start + len(tone)] += tone
        previous = note
        starts.append(start)
    index = eligible(notes)
    if limit is not None:
        index = index[notes[index, 0] <= limit - 0.11]
    iid, linked = variations(dynamics, index, draws=draws, seed=seed)
    tracks = np.broadcast_to(base, (1 + draws * 2, count)).astype(np.float32)
    stop = 0
    for pos, j in enumerate(index):
        center = starts[j]
        width = min(round(0.09 * RATE), int(0.46 * (center - starts[j - 1])))
        if j + 1 < len(starts):
            width = min(width, int(0.46 * (starts[j + 1] - center)))
        if center - width < stop:
            raise ValueError("Overlapping boundary edits")
        stop = center + width
        segments = []
        for k in (j - 1, j):
            samples, pad = carriers[k]
            mid = pad + center - starts[k]
            if mid - width < 0 or mid + width > len(samples):
                raise ValueError("Missing oscillator continuation")
            segments.append(samples[mid - width : mid + width])
        typical = np.stack(estimate(joined, features(notes, j)))
        shape = np.concatenate(
            [
                typical[None],
                project(dynamics, typical, iid[pos], strength),
                project(dynamics, typical, linked[pos], strength),
            ]
        )
        tracks[:, center - width : stop] = exchange(base, center, segments, shape, width)
    if not np.isfinite(tracks).all():
        raise ValueError("Nonfinite performance")
    return index, {
        "context": tracks[:1],
        "independent": tracks[1 : 1 + draws],
        "phrase": tracks[1 + draws :],
    }
