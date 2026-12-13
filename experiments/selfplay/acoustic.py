"""Local harmonic motion and stereo arrival measurements at detector proposals."""

import numpy as np
import soundfile as sf
from scipy import fft

RATE = 24000
FFT = 8192
HOP = 480
HARMONICS = np.r_[np.arange(1, 15), 1.5, 2.5, 3.5]


def spectrum(wave):
    width = 2592
    taper = np.hanning(width).astype(np.float32)
    padded = np.pad(wave, ((width // 2, width // 2), (0, 0)))
    slices = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)[::HOP]
    # Avoid a whole-track zero-padded input allocation.
    output = np.empty((len(slices), 2, FFT // 2 + 1), np.complex64)
    for i in range(0, len(slices), 128):
        output[i : i + 128] = fft.rfft(slices[i : i + 128] * taper, n=FFT, axis=2, workers=1)
    return output


def weighted(weights, x, axis):
    return np.sum(weights * x, axis=axis) / np.sum(weights, axis=axis).clip(min=1e-8)


def physical(spec, meta):
    start, stop, pitch = meta[:, :3].T
    span = np.maximum(stop - start, 0.04)
    samples = np.column_stack(
        [
            np.tile(
                [-0.115, -0.055, -0.015, 0.026, 0.067, 0.115, 0.165, 0.22, 0.295, 0.375, 0.46],
                (len(meta), 1),
            ),
            span * 0.68,
            span - 0.04,
            span + 0.07,
        ]
    )
    row = np.clip(np.rint((start[:, None] + samples) * RATE / HOP).astype(int), 0, len(spec) - 1)
    hz = 440 * np.exp2((pitch - 69) / 12)
    bins = hz[:, None] * HARMONICS * (FFT / RATE)
    # Probe the central shoulder and allow modest tuning drift.
    delta = np.maximum(1.5, 0.009 * bins)
    offsets = np.rint(bins[:, :, None] + delta[:, :, None] * np.arange(-2, 3)).astype(int)
    valid = bins < 0.44 * FFT
    h = offsets.clip(1, FFT // 2 - 1)
    left = spec[row[:, :, None, None], 0, h[:, None]]
    right = spec[row[:, :, None, None], 1, h[:, None]]
    power = (abs(left) ** 2 + abs(right) ** 2) * valid[:, None, :, None]
    which = np.argmax(power * np.array([0.57, 0.82, 1.0, 0.82, 0.57]), axis=3)
    idx = which[:, :, :, None]

    def pick(values):
        return np.take_along_axis(values, idx, axis=3)[:, :, :, 0]

    l = pick(left)
    r = pick(right)
    p = pick(power)
    side = (abs(r) ** 2 - abs(l) ** 2) / p.clip(min=1.0e-10)
    phase = 2 * r * np.conj(l) / p.clip(min=1.0e-10)
    amplitude = np.sqrt(p)
    before = np.mean(amplitude[:, :2], axis=1)
    early = np.mean(amplitude[:, 3:6], axis=1)
    body = np.mean(amplitude[:, 5:8], axis=1)
    middle = np.mean(amplitude[:, 8:12], axis=1)
    release = amplitude[:, -1]
    eps = 0.02 * amplitude[:, 3:8].max((1, 2), keepdims=True) + 1e-6
    floor = eps[:, 0]
    new = np.maximum(early - before, 0)

    def shape(x):
        return np.log1p(30 * x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8))

    def ratio(a, b):
        return np.log((a + floor) / (b + floor)).clip(-2.5, 2.5)

    change = np.maximum(amplitude - before[:, None], 0)
    curves = np.log1p(np.linalg.norm(amplitude[:, :, :14], axis=2) / floor)
    weight = change[:, 3:8] + 0.16 * amplitude[:, 3:8]
    stable = weighted(weight, side[:, 3:8], axis=1)
    # The real and imaginary cross-power distinguish spatial balance from delay.
    spatial = [stable[:, :8]]
    for value in (side, phase.real, phase.imag):
        means = weighted(amplitude, value, axis=2)
        attack = weighted(weight, value[:, 3:8], axis=(1, 2))
        difficulty = np.sqrt(
            weighted(weight, (value[:, 3:8] - attack[:, None, None]) ** 2, axis=(1, 2))
        )
        spatial.extend([means[:, 2:8], attack, difficulty])
    location = weighted(weight[:, :, :12], which[:, 3:8, :12] - 2.0, axis=2)
    aggregate = np.column_stack(
        [
            np.std(location, axis=1),
            np.std(curves[:, 3:10], axis=1),
            new.sum(1) / (early.sum(1) + 1e-8),
            np.max(curves[:, 3:7], axis=1),
            np.mean(curves[:, 3:7] - curves[:, 0:1], axis=1),
        ]
    )
    harmonic = np.column_stack(
        [
            shape(early),
            shape(body),
            shape(new),
            shape(middle),
            ratio(early, before)[:, :8],
            ratio(middle, early)[:, :8],
            ratio(release, body)[:, :5],
            curves,
            aggregate,
        ]
    )
    return harmonic, np.column_stack(spatial)


def describe(path, meta):
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != RATE or wave.shape[1] != 2 or not np.isfinite(wave).all():
        raise ValueError("Expected finite 24 kHz stereo audio")
    wave /= max(np.max(abs(wave)), 1.0e-6)
    spec = spectrum(wave)
    groups = [physical(spec, meta[i : i + 128]) for i in range(0, len(meta), 128)]
    return tuple(np.vstack(chunks).astype(np.float32) for chunks in zip(*groups, strict=True))


def fixed_scores(e):
    result = e.prior * e.support[:, None]
    result[:, : e.vote.shape[1]] = e.scores("joint")
    return result


def numeric(e):
    """No clock position, piece length, file hash, room tag, lineup or target-derived feature."""
    key = e.meta[:, 2]
    length = e.meta[:, 1] - e.meta[:, 0]
    register = np.exp(-0.5 * ((key[:, None] - np.arange(24, 105, 6)) / 5) ** 2)
    control = np.column_stack([key, np.log(0.04 + length), register, e.support, e.meta[:, 4:]])
    probs = np.column_stack((e.prior, e.vote, e.boosted, e.forest, fixed_scores(e)))
    return np.column_stack((control, np.sqrt(probs.clip(0, 1)))).astype(np.float32)
