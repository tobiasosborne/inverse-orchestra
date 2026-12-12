"""Pitch-conditioned attack evidence from the raw mix or a training stem."""

import numpy as np
import soundfile as sf
import soxr
from scipy.fft import rfft

LOW = 52
HIGH = 99
SR = 16000
FPS = 50


def audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return soxr.resample(x.mean(1), sr, SR)


def spectrum(x):
    """Measure partial levels and detuning in 20 ms frames of mono 16 kHz audio."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples")
    views = np.lib.stride_tricks.sliding_window_view(np.pad(x, 480), 960)[:: SR // FPS]
    win = np.hanning(961)[:-1].astype(np.float32)
    spec = np.abs(rfft(views * win, 2048, axis=1))
    freqs = 440 * 2 ** ((np.arange(LOW, HIGH + 1) - 69) / 12)
    bins = freqs[:, None] * np.arange(1, 9) * 2048 / SR
    cents = np.array([-48, -24, 0, 24, 48], dtype=np.float32)
    indices = np.rint(bins[:, :, None] * 2 ** (cents / 1200)).astype(int)
    valid = (indices[:, :, -1] < 1024).astype(np.float32)
    # Share a common acoustic level across all frames of this recording.
    level = np.quantile(spec, 0.995)
    parts = spec[:, indices.clip(max=1024)] * valid[None, :, :, None]
    peak = parts.max(3)
    pitch = (parts**2 * cents).sum((2, 3)) / (1e-8 + (parts**2).sum((2, 3)))
    db = (20 * np.log10(1e-5 + peak / np.maximum(level, 1e-7))).clip(-72, 40)
    return np.concatenate([db, pitch[:, :, None]], axis=-1).round().astype(np.int8)


def features(spec, times, pitches):
    """Interrogate the same harmonic series before, during and after a possible attack."""
    t = times.astype(int)
    p = pitches.astype(int) - LOW
    idx = (t[:, None] + np.array([-9, -5, -3, -1, 0, 1, 2, 3, 5, 8, 12])).clip(0, len(spec) - 1)
    view = spec[idx, p[:, None]].astype(np.float32)
    pre, post = view[:, 1:4, :8].mean(1), view[:, 5:8, :8].mean(1)
    growth = post - pre
    neighbor = np.maximum(
        spec[idx, (p - 1).clip(0)[:, None], :8],
        spec[idx, (p + 1).clip(max=HIGH - LOW)[:, None], :8],
    )
    relative = (view[:, :, :8] - neighbor).clip(-25, 25)
    lo = view[:, :, :3].mean(2)
    hi = view[:, :, 3:8].mean(2)
    slope = relative[:, :, :3].mean(2)
    hiss = relative[:, :, 3:8].mean(2)
    center = view[:, :, 8]
    cols = [lo, hi, slope, hiss, center, post, growth, relative[:, 5:8].mean(1)]
    for v in (lo, hi, slope, hiss):
        a, b = v[:, 1:3].mean(1), v[:, 5:9].mean(1)
        cols.extend([b - a, b - v[:, 3:6].min(1), b - v[:, 8:].mean(1), np.ptp(v[:, 3:8], axis=1)])
    return np.column_stack(cols).astype(np.float32)
