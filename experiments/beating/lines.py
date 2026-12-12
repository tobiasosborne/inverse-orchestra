"""Orthogonal harmonic-line competition in the observed and pitch-corrected signals."""

import numpy as np
from scipy.fft import fft

from .motion import average, odd, pool
from .partials import EPS, FPS, PARTIALS

SIZE = 1024
CENTS = np.arange(-54, 55, 2, dtype=float)
NAMES = (
    "raw_lock",
    "raw_second",
    "raw_support",
    "aligned_second",
    "aligned_support",
    "aligned_odd",
    "aligned_split",
    "window_second",
    "window_support",
    "window_persistence",
)


def _sample(z, bins, center):
    """Sample complex coefficients with an explicit centered phase origin."""
    transform = fft(z, n=SIZE, axis=-1, workers=1)
    rotate = np.exp(2j * np.pi * center[:, None] * np.fft.fftfreq(SIZE)).astype(np.complex64)
    transform *= rotate[:, None, :]
    lo = np.floor(bins).astype(int)
    fraction = (bins - lo).astype(np.float32)
    left = np.take_along_axis(transform, lo % SIZE, axis=-1)
    right = np.take_along_axis(transform, (lo + 1) % SIZE, axis=-1)
    return left + (right - left) * fraction


def _fit(field, z, window, bins, *, validate=False):
    w = field.weights
    center = window @ np.arange(window.shape[-1])
    energy = pool(abs(z) ** 2, window)
    amplitude = _sample(z * window[:, None, :], bins, center)
    power = abs(amplitude) ** 2 / (energy[:, :, None] + EPS)
    single = np.einsum("bhk,bh->bk", power, w)
    row = np.arange(len(w))
    a = single.argmax(axis=1)
    best = amplitude[row, :, a]
    shift = bins - bins[row, :, a][:, :, None]
    # Remove the best sinusoid's leakage *before* estimating a competing
    # line. The Gram denominator accounts for their nonorthogonality.
    kernel = _sample(window[:, None, :], shift, center)
    residual = amplitude - best[:, :, None] * kernel
    gain = abs(residual) ** 2 / (np.maximum(0, 1 - abs(kernel) ** 2) + 0.04)
    gain = np.minimum(1, gain / (energy[:, :, None] + EPS))
    distance = abs(CENTS[None, :] - CENTS[a, None])
    gain *= ((distance >= 6) & (distance <= 54))[:, None, :]
    score = np.einsum("bhk,bh->bk", gain, w)
    b = score.argmax(axis=1)
    peak = gain[row, :, b]
    support = average(np.minimum(1, peak / 0.1), w)
    if not validate:
        return (
            single[row, a],
            score[row, b],
            support,
            average(peak, odd(w)),
            np.where(score[row, b] > 1e-4, distance[row, b], 0),
        ), score
    # Select a secondary detuning on the odd partials, measure its gain
    # on the even ones and vice versa. A lone interfering peak fails here.
    even = w * ((PARTIALS + 1) % 2)
    even /= np.maximum(EPS, even.sum(axis=1, keepdims=True))
    odd_score = np.einsum("bhk,bh->bk", gain, odd(w))
    even_score = np.einsum("bhk,bh->bk", gain, even)
    cross = (
        odd_score[row, even_score.argmax(axis=1)] + even_score[row, odd_score.argmax(axis=1)]
    ) / 2
    cross[even.sum(axis=1) == 0] = 0
    first = power[row, :, a]
    ratio = average(peak / np.maximum(0.05, 1.05 - first), w)
    # Improvement when removing the first line from the joint fit.
    reverse = np.maximum(0, first + peak - power[row, :, b])
    paired = average(np.minimum(peak, reverse), w)
    return cross, ratio, support, paired


CHECKS = ("cross_harmonics", "residual_fraction", "persistent_support", "paired_gain")


def lines(field, aligned, steady):
    bins = (
        field.f0[:, None, None] * PARTIALS[None, :, None] * (np.exp2(CENTS / 1200) - 1) * SIZE / FPS
    )
    raw, _ = _fit(field, field.samples, field.window, bins)
    clean, _ = _fit(field, aligned, field.window, bins)
    features = [*raw[:3], *clean[1:]]
    frames = []
    checked = []
    strengths = []
    t = np.arange(field.window.shape[1]) / FPS
    for fraction in (0.25, 0.5, 0.75):
        shift = t - field.duration[:, None] * fraction
        sigma = np.minimum(0.048, field.duration[:, None] * 0.22)
        window = field.window * np.exp(-0.5 * (shift / sigma) ** 2)
        window = (window / window.sum(axis=1, keepdims=True)).astype(np.float32)
        fit, profile = _fit(field, aligned, window, bins)
        checked.append(_fit(field, steady, window, bins, validate=True))
        frames.append(fit[1:3])
        strengths.append(profile)
    mean, support = np.mean(frames, axis=0)
    common = np.mean(strengths, axis=0).max(axis=1)
    cross, ratio, _, paired = np.mean(checked, axis=0)
    persistent = np.min([v[2] for v in checked], axis=0)
    return [*features, mean, support, common / (mean + 0.01)], [cross, ratio, persistent, paired]
