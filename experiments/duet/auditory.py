"""Measure attributed harmonic energy from the two predicted stems."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d

from .separate import SR

SIZE = 2048
HOP = 320
FPS = SR // HOP
PITCHES = np.arange(21, 109)
FREQ = 440 * 2 ** ((PITCHES - 69) / 12)
HARMONICS = np.arange(1, 9)
BINS = FREQ[:, None] * HARMONICS * SIZE / SR


def curve(x):
    view = np.lib.stride_tricks.sliding_window_view(np.pad(x, SIZE // 2), SIZE)[::HOP]
    win = np.hanning(SIZE + 1)[:-1].astype(np.float32)
    result = []
    for block in np.array_split(view, 1 + len(view) // 512):
        mat = abs(rfft(block * win))
        # Account for modest tuning and vibrato. Use maximum nearby amplitude
        # rather than treating a silent Fourier bin as a missing fundamental.
        mag = maximum_filter1d(mat, 3, axis=1)
        pos = np.rint(BINS).astype(int).clip(0, mat.shape[1] - 1)
        offset = np.maximum(1, np.rint(BINS * 0.013).astype(int))
        values = np.maximum.reduce(
            [mag[:, (pos + k * offset).clip(0, mat.shape[1] - 1)] for k in (-1, 0, 1)]
        )
        values *= BINS < SIZE * 0.485
        result.append(
            np.stack(
                [
                    values[:, :, 0],
                    np.linalg.norm(values[:, :, :3], axis=2),
                    np.linalg.norm(values[:, :, 3:], axis=2),
                ],
                axis=2,
            )
        )
    return np.vstack(result)


def measured(stems):
    score = np.stack([curve(x) for x in stems], axis=0)
    # One common level, relative to the performance.
    level = max(1e-8, np.quantile(score[:, :, :, 1], 0.98))
    return (
        np.rint(20 * np.log10(np.maximum(score / level, 0.0001)) * 1.5)
        .clip(-120, 120)
        .astype(np.int8)
    )
