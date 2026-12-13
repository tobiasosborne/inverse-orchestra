"""Mono pressure and spatial diagnostics. Each block is independently level-invariant."""

import numpy as np
from scipy import fft
from scipy.ndimage import uniform_filter1d

from .model import RATE

EDGES = 75 * 2.0 ** (np.arange(29) / 4)
CENTERS = np.sqrt(EDGES[:-1] * EDGES[1:])


def bands(x, width=3840, hop=1920):
    """Band energies, retaining only complete analysis frames."""
    if x.ndim != 1 or len(x) < width:
        raise ValueError("Supply at least one complete mono frame")
    windows = np.lib.stride_tricks.sliding_window_view(x, width)[::hop]
    taper = np.hanning(width).astype(np.float32)
    bins = np.searchsorted(np.fft.rfftfreq(width, 1 / RATE), EDGES)
    result = []
    for i in range(0, len(windows), 256):
        z = fft.rfft(windows[i : i + 256] * taper, axis=1)
        p = z.real**2 + z.imag**2
        result.append(np.add.reduceat(p, bins, axis=1, dtype=float)[:, :-1])
    return np.vstack(result)


def db(power):
    return 10 * np.log10(np.maximum(1e-6, power))


def normalized(power):
    return db(power / max(power.sum(1).mean(), 1e-16))


def width_db(audio):
    scales = np.mean((audio[:, 0].astype(float) + audio[:, 1]) ** 2)
    return float(db(np.mean((audio[:, 0].astype(float) - audio[:, 1]) ** 2) / max(scales, 1e-16)))


def tuning(x):
    """A circular pitch offset estimate pooled across prominent local spectral peaks."""
    width = 8192
    n = len(x) // width
    if not n:
        return 0.0, 0.0
    use = np.linspace(0, n - 1, min(n, 360)).round().astype(int)
    cols = x[: width * n].reshape(-1, width)[use]
    z = abs(fft.rfft(cols * np.hanning(width), 2 * width, axis=1))[:, :1800]
    i, j = np.where(
        (z[:, 1:-1] > z[:, :-2])
        & (z[:, 1:-1] > z[:, 2:])
        & (z[:, 1:-1] > 0.075 * z.max(1, keepdims=True))
    )
    j += 1
    a, b, c = z[i, j - 1], z[i, j], z[i, j + 1]
    freq = (j + 0.5 * (c - a) / (2 * b - a - c)) * RATE / (2 * width)
    midi = 69 + 12 * np.log2(freq / 440)
    keep = (midi >= 42) & (midi < 92)
    weights = b[keep]
    vector = (weights * np.exp(2j * np.pi * midi[keep])).sum() / max(weights.sum(), 1e-8)
    return float(100 * np.angle(vector) / (2 * np.pi)), float(abs(vector))


def descriptor(wave):
    if wave.ndim != 2 or wave.shape[1] != 2 or not np.isfinite(wave).all():
        raise ValueError("Expected finite stereo pressure")
    mid = wave.mean(1)
    p = bands(mid)
    level = p.sum(1)
    center = p[:, 4:24]
    mean = center.sum(1, keepdims=True)
    envelope = db(level / max(level.mean(), 1e-16))
    texture = np.std(envelope - uniform_filter1d(envelope, 7))
    return {
        "bands": normalized(p),
        "color": db(center / np.maximum(mean, 1e-16)),
        "dynamics": envelope,
        "stereo": width_db(wave),
        "texture": float(texture),
        "tuning": tuning(mid)[0],
    }


def distance(reference, response):
    metrics = {k: float(np.mean(np.abs(reference[k] - response[k]))) for k in reference}
    metrics["tuning"] = min(metrics["tuning"], abs(100 - metrics["tuning"]))
    return metrics
