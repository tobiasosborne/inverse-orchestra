"""Convert anonymous audio to the short-time sample grid."""

import numpy as np
import soxr

from experiments.singing import FPS, RATE


def prepare(audio, sr):
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 2 and x.shape[1] >= 1:
        x = x[:, :2].mean(1)
    if (
        not isinstance(sr, (int, np.integer))
        or x.ndim != 1
        or not len(x)
        or not np.isfinite(x).all()
        or not 8000 <= sr <= 192000
    ):
        raise ValueError("Expected finite audio in samples or samples × channels")
    sr = int(sr)
    frames = (len(x) * FPS + sr - 1) // sr
    samples = (len(x) * RATE + sr - 1) // sr
    y = x if sr == RATE else soxr.resample(x, sr, RATE)
    return np.pad(y, (0, max(0, samples - len(y))))[:samples], frames
