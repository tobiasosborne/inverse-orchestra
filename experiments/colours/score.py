"""Phase-insensitive scoring of dry single-note waveforms at 24 kHz."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .material import RATE, trim

EDGES = 32 * np.exp2(np.arange(102) / 12)


def spectrum(x, start, end):
    y = x[round(RATE * start) : round(RATE * end)]
    if not len(y):
        raise ValueError("Empty spectral frame")
    fft = 65536
    power = abs(np.fft.rfft(y * np.hanning(len(y)), fft)) ** 2
    bands = np.histogram(np.fft.rfftfreq(fft, 1 / RATE), bins=EDGES, weights=power)[0]
    shape = np.sqrt(gaussian_filter1d(bands, 1.35).clip(min=0))
    return shape / max(1e-10, np.linalg.norm(shape))


def curve(x):
    def power(a, b):
        y = x[round(RATE * a) : round(RATE * b)]
        return np.sum(y.astype(float) ** 2) / round((b - a) * RATE)

    ref = max(1e-14, power(0.0, 0.10))
    return np.array(
        [
            10 * np.log10(max(1e-5, power(a, b) / ref))
            for a, b in ((0.12, 0.25), (0.30, 0.5), (0.60, 1.0), (1.1, 1.6))
        ]
    )


def measure(x, *, short=False, roll=False):
    x = trim(x)
    data = {"attack": spectrum(x, 0, 0.07)}
    if not short:
        data["body"] = spectrum(x, 0.15, 1.6) if roll else spectrum(x, 0.08, 0.38)
        data["decay"] = curve(x)
    return data


def distance(target, estimate):
    return {
        k: float(np.mean(abs(y - estimate[k])) if k == "decay" else np.sum((y - estimate[k]) ** 2))
        for k, y in target.items()
    }
