"""Test whether a singer trained in a low register can listen to higher voices."""

import numpy as np
import soxr

from experiments.lied.audio import prepare
from experiments.lied.network import KEYS
from experiments.lied.read import posterior
from experiments.singing import FPS, RATE

STEPS = (0, -3, -6, -9, -12, 3)


def restore(estimate, steps, count):
    """Undo resampling on both axes with linear interpolation in original time."""
    if type(steps) is not int or abs(steps) >= KEYS or count <= 0:
        raise ValueError("Invalid register or duration")
    if estimate.ndim != 2 or len(estimate) < 1 + 2 * KEYS or not estimate.shape[1]:
        raise ValueError("Bad posterior shape")
    # At raw time t the faster recording has already reached its sample at t / speed.
    pos = np.minimum(np.arange(count) * 2 ** (-steps / 12), estimate.shape[1] - 1)
    left = pos.astype(int)
    right = np.minimum(left + 1, estimate.shape[1] - 1)
    frac = (pos - left).astype(np.float32)
    result = np.zeros((2, KEYS, count), np.float32)
    values = estimate[1 : 1 + 2 * KEYS].reshape(2, KEYS, -1)
    i = np.arange(KEYS)
    keep = (i + steps >= 0) & (i + steps < KEYS)
    selected = values[:, i[keep] + steps]
    result[:, keep] = selected[:, :, left] * (1 - frac) + selected[:, :, right] * frac
    return result


def estimate(reader, wave, sr, steps=STEPS):
    x, count = prepare(wave, sr)
    for shift in steps:
        ratio = 2 ** (shift / 12)
        signal = soxr.resample(x, RATE * ratio, RATE) if shift else x
        size = (len(signal) * FPS + RATE - 1) // RATE
        a = posterior(reader.models, signal, size, reader.device, batch=8)
        yield shift, restore(a, shift, count)
