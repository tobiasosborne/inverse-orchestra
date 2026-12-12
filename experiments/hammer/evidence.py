"""Demodulate held piano strings before differencing successive windows."""

import numpy as np
import soxr
from scipy.fft import rfft

from experiments.duet.players import closest, frequencies

RATE = 16000
FPS = 50
N = 4096
WIDTH = 1920
HOP = RATE // FPS
PARTIALS = 8
KEYS = np.arange(21, 109)
LAGS = (2, 5)


def pitches(bank):
    voice = {k[6:]: v for k, v in bank.items() if k.startswith("piano_")}
    rows = []
    for p in KEYS:
        _, (cents, stretch, _) = closest(voice, p)
        rows.append(frequencies(p + cents / 100, stretch)[:PARTIALS])
    return np.array(rows)


def demodulate(x, rate, hz):
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono audio")
    x = soxr.resample(x.astype(np.float32), rate, RATE)
    # Pad the window symmetrically around DFT time zero so adjacent bins
    # interpolate as complex amplitudes without an alternating phase flip.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, WIDTH // 2), WIDTH)[::HOP]
    win = np.hanning(WIDTH + 1)[:-1].astype(np.float32)
    pos = (N * hz / RATE).clip(0, N // 2 - 1)
    left = pos.astype(int)
    weight = (pos - left).astype(np.float32)
    out = np.empty((len(frames), *hz.shape), np.complex64)
    for start in range(0, len(frames), 256):
        block = frames[start : start + 256] * win
        padded = np.zeros((len(block), N), np.float32)
        padded[:, : WIDTH // 2] = block[:, WIDTH // 2 :]
        padded[:, -WIDTH // 2 :] = block[:, : WIDTH // 2]
        ft = rfft(padded)
        out[start : start + len(block)] = ft[:, left] * (1 - weight) + ft[:, left + 1] * weight
    out[:, hz >= 7600] = 0
    out *= np.exp((-2j * np.pi / FPS) * np.arange(len(out))[:, None, None] * hz)
    return out


def features(z, coherent):
    strength = abs(z)
    baseline = np.sqrt(np.mean(strength**2))
    seq = z if coherent else strength
    views = [strength]
    for lag in LAGS:
        views.append(abs(seq - np.pad(seq, ((lag, 0), (0, 0), (0, 0)))[:-lag]))
    v = np.concatenate(views, axis=2)
    return (np.log1p(v * (50 / max(baseline, 1e-8))) / 3).astype(np.float32)
