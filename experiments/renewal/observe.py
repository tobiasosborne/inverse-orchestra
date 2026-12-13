"""A ten-millisecond lattice of possible reattacks in a mixed recording."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d

from experiments.performances.warp import RATE
from orchestra.parts import NTRAIN

FPS = 100
FFT = 2048
HOP = RATE // FPS
SHIFT = 237


def grid(rows, n):
    """Eligible (parent note, frame) pairs, with earlier same-key holds cut off."""
    if (
        rows.ndim != 2
        or rows.shape[1] != 6
        or not np.isfinite(rows).all()
        or np.any(rows[:, 0] < 0)
        or np.any(rows[:, 0] >= rows[:, 1])
        or np.any(rows[:, 2:4] != rows[:, 2:4].round())
        or np.any((rows[:, 2] < 0) | (rows[:, 2] > 127) | (rows[:, 3] < 0))
    ):
        raise ValueError("Invalid attacks")
    left = {}
    spans = []
    for i in np.argsort(-rows[:, 0], kind="stable"):
        a, b, p, k = rows[i, :4]
        if k >= NTRAIN:
            continue
        key = (p, k)
        stop = min(b - 0.04, left.get(key, np.inf) - 0.10000001)
        left[key] = a
        lo = int(np.floor((a + 0.10000001) * FPS)) + 1
        hi = min(n, int(np.floor(stop * FPS)) + 1)
        if hi > lo:
            spans.append(np.column_stack([np.full(hi - lo, i), np.arange(lo, hi)]))
    if not spans:
        return np.empty((0, 2), dtype=int)
    return np.vstack(spans[::-1]).astype(int)


def timing(rows, pairs, n):
    """Density of other detected attacks, the held note and position inside it."""
    parent, frame = pairs.T
    i = np.rint(rows[:, 0] * FPS).astype(int).clip(0, n - 1)
    activity = gaussian_filter1d(np.bincount(i, minlength=n).astype(float), 1.6)
    weight = gaussian_filter1d(np.bincount(i, weights=rows[:, 5], minlength=n), 1.6)
    t, end, pitch, part, _, confidence = rows[parent].T
    return np.column_stack(
        [
            pitch,
            part,
            confidence,
            end - t,
            frame / FPS - t,
            end - frame / FPS,
            activity[frame],
            weight[frame],
            uniform_filter1d(activity, 41)[frame],
        ]
    )


def spectrogram(x):
    """Complex short-time spectra at 12 kHz in source clock coordinates."""
    if x.ndim != 1 or not np.isfinite(x).all() or len(x) < RATE * 2:
        raise ValueError("Expected finite mono audio of at least two seconds")
    width = 960
    window = np.hanning(width).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, width // 2), width)[::HOP]
    return np.concatenate(
        [
            rfft(frames[i : i + 200] * window, FFT, axis=1, workers=1)
            for i in range(0, len(frames), 200)
        ]
    )


def novelty(levels):
    rise = np.maximum(0, levels[2:] - levels[:-2]).sum(1)
    mass = (levels[2:] + levels[:-2]).sum(1)
    return np.pad(rise / np.maximum(1e-8, mass), 1, mode="edge")


def contour(signal):
    """Sharpness and support for a train of strokes 90 to 320 ms apart."""
    blurred = gaussian_filter1d(signal, 1.3, mode="nearest")
    center = maximum_filter1d(blurred, 5)
    padded = np.pad(blurred, 64)
    t = np.arange(len(signal)) + 64
    lag = np.arange(9, 33)[None, :]
    sides = np.maximum(0, padded[t[:, None] - lag] + padded[t[:, None] + lag])
    outer = padded[t[:, None] - 2 * lag] + padded[t[:, None] + 2 * lag]
    line = sides + 0.55 * outer
    best = line.max(1) / 3.1
    common = uniform_filter1d(blurred, 61)
    return np.column_stack(
        [
            blurred,
            center,
            common,
            center - common,
            best,
            best - common,
            blurred - padded[t - 3],
            blurred - padded[t + 3],
        ]
    )


def phase_bend(z):
    """The phase second difference cancels any constant frequency offset."""
    a, b, c = z[:-6], z[3:-3], z[6:]
    product = a * c * np.conj(b) ** 2
    weight = np.sqrt(np.abs(product))
    loss = np.clip(1 - product.real / np.maximum(abs(product), 1e-12), 0, 2)
    result = (weight * loss).sum(1) / np.maximum(weight.sum(1), 1e-8)
    return np.pad(result, 3, mode="edge")


def harmonic(spec, pitch):
    f0 = 440 * 2 ** ((pitch - 69) / 12)
    harmonics = np.arange(1, 13)
    f = f0 * harmonics
    mask = f < 5400
    f = f[mask]
    step = np.maximum(21, f * 0.045)
    index = np.rint(np.stack([f, f - step, f + step]) * FFT / RATE).astype(int).clip(0, FFT // 2)
    z, lo, hi = (spec[:, k] for k in index)
    level = abs(z)
    excess = np.maximum(0, level - 0.42 * (abs(lo) + abs(hi)))
    total = np.log1p(level.sum(axis=1))
    specificity = excess.sum(1) / np.maximum(level.sum(1), 1e-7)
    slope = gaussian_filter1d(total, 2, order=1)
    magnitude = np.column_stack(
        [
            contour(novelty(np.sqrt(level))),
            contour(novelty(np.sqrt(excess))),
            specificity,
            total - uniform_filter1d(total, 51),
            slope,
            np.pad(slope, 3)[0 : len(slope)],
            np.pad(slope, 3)[6:],
        ]
    )
    angle = contour(phase_bend(z))
    return np.column_stack([magnitude, angle])


def observe(rows, x, *, displaced=False):
    """Share spectra across simultaneous notes, with an optional waveform-only shift."""
    spec = spectrogram(x)
    n = len(spec)
    grid_rows = grid(rows, n)
    i, t = grid_rows.T
    ctrl = (t + SHIFT) % n if displaced else t
    raw = timing(rows, grid_rows, n)
    wide = contour(novelty(np.sqrt(abs(spec[:, 8:930]))))[ctrl]
    harmonic_rows = np.empty((len(i), 29), dtype=float)
    pitches = rows[i, 2]
    for pitch in np.unique(pitches):
        mask = pitches == pitch
        harmonic_rows[mask] = harmonic(spec, pitch)[ctrl[mask]]
    result = np.column_stack([raw, wide, harmonic_rows]).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite stroke features")
    return grid_rows, result


WIDTHS = {"timing": 9, "broad": 17, "magnitude": 38, "full": 46}
