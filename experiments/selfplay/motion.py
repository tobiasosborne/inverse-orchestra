"""Measure fine periodic motion near a proposed fundamental in the mono sum."""

import numpy as np
import soundfile as sf
from scipy import fft

from .acoustic import HOP, RATE, weighted


def space(x):
    width = 1920
    signal = np.pad(x, (width // 2, width // 2 + 120))
    slices = np.lib.stride_tricks.sliding_window_view(signal, width)
    taper = np.hanning(width).astype(np.float32)
    a = slices[:-120:HOP]
    b = slices[120::HOP]
    bins = np.arange(1025) * RATE / 2048.0
    correct = np.exp(-2j * np.pi * bins * 120 / RATE)
    amp = np.empty((len(a), 1025), np.float32)
    drift = np.empty_like(amp)
    for i in range(0, len(a), 96):
        z = fft.rfft(a[i : i + 96] * taper, n=2048, workers=1)
        w = fft.rfft(b[i : i + 96] * taper, n=2048, workers=1)
        amp[i : i + len(z)] = abs(z)
        drift[i : i + len(z)] = np.angle(correct * w * np.conj(z)) * (RATE / (2 * np.pi * 120))
    return bins, amp, drift


def modulation(path, meta):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != RATE:
        raise ValueError("Wrong listening rate")
    bins, amp, drift = space(audio.mean(1))
    start, end, pitch = meta[:, :3].T
    harmonic = np.arange(1, 11)
    hz = 440 * np.exp2((pitch - 69) / 12)[:, None] * harmonic
    h = (hz * (2048 / RATE)).round().astype(int).clip(1, 1024)
    t = np.arange(40) * 0.02 + 0.025
    row = np.rint((start[:, None] + t) * RATE / HOP).astype(int).clip(0, len(amp) - 1)
    strength = amp[row[:, :, None], h[:, None]]
    delta = drift[row[:, :, None], h[:, None]] + (bins[h] - hz)[:, None]
    cents = (1731 * delta / hz[:, None]).clip(-180, 180)
    valid = (hz < 7600)[:, None] & (
        t[None, :, None] < np.clip((end - start)[:, None, None], 0.15, 0.85)
    )
    conf = valid * strength**0.9 * np.exp(-0.5 * (cents / 68) ** 2)
    trajectory = weighted(conf, cents, axis=2)
    divergence = weighted(conf, abs(cents - trajectory[:, :, None]), axis=2)
    good = (valid.any(2) & (conf.sum(2) > 0)).astype(float)
    center = weighted(good, trajectory, axis=1)
    var = weighted(good, (trajectory - center[:, None]) ** 2, axis=1)
    speed = weighted(good[:, 1:], abs(np.diff(trajectory, axis=1)), axis=1)
    curve = (trajectory - center[:, None]) * good
    spectra = abs(fft.rfft(curve, n=100, axis=1)) ** 2
    vibrato = spectra[:, 8:16].sum(1) / spectra.sum(1).clip(min=1e-8)
    track = weighted(conf, cents, axis=1)
    spread = weighted(conf, abs(cents - track[:, None]), axis=1)
    # Interharmonic energy provides a contrast cue when ordinary harmonics collide.
    low = amp[row[:, :, None], (h - 3).clip(min=1)[:, None]]
    high = amp[row[:, :, None], (h + 3).clip(max=1024)[:, None]]
    ratio = weighted(
        conf, (strength - 0.5 * (low + high)) / (strength + 0.5 * (low + high) + 1e-7), axis=1
    )
    velocity = weighted(conf[:, :5], cents[:, :5], axis=1)
    return np.column_stack(
        [
            center,
            np.sqrt(var),
            speed,
            vibrato,
            weighted(good, divergence, axis=1),
            spread[:, :7],
            ratio[:, :8],
            velocity[:, :5],
        ]
    ).astype(np.float32)
