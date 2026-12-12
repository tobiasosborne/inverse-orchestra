"""Frame-level pitch, shape and bow-noise measurements from isolated development tracks."""

import itertools

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d, median_filter

RATE = 44100
STEP = 441
NFFT = 8192
SIZE = 2048
H = np.arange(1, 41)
BANDS = np.array([180, 490, 930, 1550, 2500, 3800, 5900, 8700, 12700, 17500])


def hz(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def norm(x):
    return np.maximum(1e-10, np.linalg.norm(x, axis=-1, keepdims=True))


def observations(x, notes):
    """Measure a single foreground line, excluding ambiguous overlapping interiors."""
    ticks = np.arange(len(x) // STEP) * STEP / RATE
    which = np.searchsorted(notes[:, 0], ticks, side="right") - 1
    age = ticks - notes[which, 0]
    left = notes[which, 1] - ticks
    active = (age >= 0) & (left > 0) & (which >= 0)
    # Ignore simultaneous stops. The experiment is for a monophonic solo.
    sounding = np.zeros(len(ticks), int)
    for start, end, *_ in notes:
        sounding += (ticks >= start) & (ticks < end)
    frames = np.flatnonzero(active & (sounding == 1))
    view = np.lib.stride_tricks.sliding_window_view(np.pad(x, SIZE // 2), SIZE)[::STEP]
    win = np.hanning(SIZE + 1)[:-1]
    cents = np.arange(-90, 98, 2)
    result = []
    for group in np.array_split(frames, 1 + len(frames) // 100):
        spec = abs(rfft(view[group] * win, n=NFFT)) * (2 / win.sum())
        target = notes[which[group], 2]
        tested = hz(target[:, None] + cents / 100)
        pos = np.rint(tested[:, :, None] * H[:12] * NFFT / RATE).astype(int)
        i = np.arange(len(group))
        valid = pos < NFFT // 2
        sample = spec[i[:, None, None], pos.clip(0, NFFT // 2)] * valid
        # Power at harmonic multiples helps even when the first harmonic is weak.
        best = (sample**0.70 * H[:12] ** 0.3).sum(axis=2).argmax(axis=1)
        f0 = tested[i, best]
        bins = f0[:, None] * H * NFFT / RATE
        u = bins.astype(int).clip(0, NFFT // 2 - 1)
        t = (bins - u).clip(0, 1)
        harmonics = ((1 - t) * spec[i[:, None], u] + t * spec[i[:, None], u + 1]) * (
            bins < NFFT * 0.45
        )
        power = norm(harmonics)
        confidence = np.minimum(1.0, (power / norm(spec)) ** 2 * 6)
        air = []
        for a, b in itertools.pairwise(BANDS):
            band = spec[:, round(a * NFFT / RATE) : round(b * NFFT / RATE)]
            # Keep only robust band levels from between the spectral peaks.
            air.append(np.quantile(band, 0.22, axis=1) * np.sqrt(band.shape[1] / 6))
        result.append(
            np.column_stack(
                [
                    which[group],
                    ticks[group],
                    target,
                    cents[best],
                    power,
                    confidence,
                    harmonics / power,
                    np.column_stack(air) / power,
                ]
            )
        )
    return np.vstack(result)


def controls(note, frames, reference):
    a, b, p = note[:3]
    age = frames[:, 1] - a
    left = b - frames[:, 1]
    delta = gaussian_filter1d(median_filter(frames[:, 3], 3, mode="nearest"), 0.65)
    loud = 20 * np.log10(frames[:, 4] / reference)
    return np.column_stack([np.full(len(age), p), age, left, delta, loud])


def extract(x, notes):
    data = observations(x, notes)
    ref = np.median(data[data[:, 5] > 0.7, 4])
    if not ref > 0:
        raise ValueError("No stable harmonics")
    pieces = []
    for j, note in enumerate(notes):
        row = data[data[:, 0] == j]
        if len(row) < 7 or np.median(row[:, 5]) < 0.52:
            continue
        if np.max(np.diff(row[:, 1])) > 0.016:
            continue
        curve = controls(note, row, ref)
        if np.median(curve[:, 4]) < -17:
            continue
        # Relative dynamic controls, confidence and normalized harmonic profiles.
        pieces.append(np.column_stack([np.full(len(row), j), curve, row[:, 5:]]))
    return np.vstack(pieces).astype(np.float32)
