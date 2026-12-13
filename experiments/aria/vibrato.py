"""Estimate periodic pitch motion shared by several partials of one note."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from experiments.lied.network import KEYS
from experiments.singing import FPS, HOP, PITCH_MIN, RATE


def motion(wave, count):
    """Estimate coherent pitch motion near the vocal vibrato band in an orchestral mix.

    Compare both flanks of every partial in short Fourier windows, then
    demodulate the slopes across time. Independent noise energy and the
    self-energy of a single wavering partial do not earn cross terms.
    """
    if (
        wave.ndim != 1
        or not np.isfinite(wave).all()
        or abs(count - len(wave) / HOP) > 1
        or count <= 0
    ):
        raise ValueError("Invalid 16 kHz waveform or frame count")
    width, fft = 1152, 4096
    window = np.hanning(width).astype(np.float32)
    hz = 440 * np.exp2((np.arange(KEYS) + PITCH_MIN - 69) / 12)
    partials = hz[:, None] * np.arange(1, 10)
    # A shoulder spans at least one main-lobe half width for a low note.
    step = np.maximum(16.0, partials * 0.041)
    bins = np.clip(
        (partials[..., None] + step[..., None] * np.array([-1, 0, 1])) * fft / RATE, 0, fft // 2 - 1
    )
    left = bins.astype(int)
    offsets = (bins - left).astype(np.float32)
    weights = (partials < 0.45 * RATE) * np.minimum(1, partials / 640.0)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(wave, (width // 2, width // 2 + HOP)), width
    )[::HOP]
    slopes = np.empty((count, KEYS, partials.shape[1]), np.float32)
    for k in range(0, count, 256):
        block = frames[k : min(k + 256, count)]
        power = np.abs(rfft(block * window, fft))
        scale = np.maximum(1e-6, np.sqrt((power**2).sum(axis=1)))
        mag = (power[:, left] * (1 - offsets) + power[:, left + 1] * offsets) / scale[
            :, None, None, None
        ]
        # Ignore weak partials and candidates in the valley between two peaks.
        low, centre, high = np.moveaxis(mag, -1, 0)
        balance = (high - low) / (high + low + 0.035)
        slopes[k : k + len(block)] = balance * weights[None] * np.minimum(1, centre / 0.04)
    slopes -= gaussian_filter1d(slopes, 2, axis=0)
    t = np.arange(count, dtype=np.float32) / FPS
    levels = []
    for f in (2.0, 4.7, 5.7, 6.7, 7.7, 10.0):
        weights = np.exp((2j * np.pi * f) * t)[:, None, None]
        p = gaussian_filter1d(slopes * weights, 3.8, axis=0, mode="constant")
        coherent = np.abs(p.sum(2)) ** 2 - (np.abs(p) ** 2).sum(2)
        levels.append(coherent.T)
    baseline = np.maximum(levels[0], levels[-1])
    wide = np.max(levels[1:-1], axis=0)
    return np.sqrt(np.maximum(0, wide - 0.7 * np.maximum(0, baseline)))
