"""Common pitch motion, harmonic phase locking and amplitude modulation."""

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import gaussian_filter1d

from .partials import EPS, FPS, FRAMES, HOP, LEAD, PARTIALS

NAMES = (
    "isolation",
    "effective_partials",
    "odd_fraction",
    "common_motion",
    "independent_motion",
    "phase_lock",
    "phase_lock_odd",
    "phase_stability",
    "am_depth",
    "shared_am",
    "beat_score",
    "beat_support",
    "beat_contrast",
)


def average(value, w):
    return np.einsum("bh,bh->b", value, w)


def pool(value, window):
    return np.einsum("bht,bt->bh", value, window)


def odd(w):
    weights = w * (PARTIALS % 2)
    return weights / np.maximum(weights.sum(axis=1, keepdims=True), EPS)


def _track(field):
    """Estimate the common deviation from nominal F0, in cycles per second."""
    z, w, window = field.samples, field.weights, field.window
    power = abs(z) ** 2
    reliable = power / (power + 0.2 * field.energy[:, :, None] + EPS)
    weights = reliable * w[:, :, None]
    weights /= np.maximum(EPS, weights.sum(axis=1, keepdims=True))
    shift = np.angle(z[:, :, 1:] * z[:, :, :-1].conj()) * FPS / (2 * np.pi)
    deviation = shift / PARTIALS[None, :, None]
    bound = field.f0[:, None, None] * 0.045
    clipped = np.clip(deviation, -bound, bound)
    center = (weights[:, :, 1:] * clipped).sum(axis=1)
    # One robust step suppresses a partial near a phase slip.
    residual = (clipped - center[:, None, :]) / (2 + bound * 0.35)
    weight = weights[:, :, 1:] / (1 + residual**2)
    motion = (weight * clipped).sum(axis=1) / (EPS + weight.sum(axis=1))
    motion = gaussian_filter1d(motion, sigma=3.0, axis=1)
    f = np.cumsum(motion / FPS, axis=1)
    phase = np.pad(f, ((0, 0), (1, 0)))[:, None, :] * PARTIALS[None, :, None]
    corrected = z * np.exp(-2j * np.pi * phase).astype(np.complex64)
    dev = motion - (motion * window[:, 1:]).sum(axis=1, keepdims=True)
    total = np.sqrt((dev**2 * window[:, 1:]).sum(axis=1))
    scatter = np.minimum(1, abs((deviation - motion[:, None, :]) / bound))
    differential = np.einsum("bht,bht,bt->b", weights[:, :, 1:], scatter, window[:, 1:])
    return corrected, total / field.f0, differential


def _modulation(field):
    """Does power fluctuate at rates proportional to harmonic order?"""
    w, window = field.weights, field.window
    amplitude = abs(field.samples)
    normalized = amplitude / np.sqrt(EPS + field.energy[:, :, None])
    centered = normalized - pool(normalized, window)[:, :, None]
    energy = pool(centered**2, window)
    shared = np.einsum("bht,bh->bt", centered, w)
    total = average(energy, w)
    common = (shared**2 * window).sum(axis=1) / (EPS + total)
    common[total < 1e-6] = 0
    delta = centered - shared[:, None, :]
    # Compare beating at h*df with a common tremolo rate across partials.
    spectrum = abs(rfft(delta * window[:, None, :], n=1024, axis=-1, workers=1)) ** 2
    f = field.f0[:, None] * (np.exp2(np.arange(3, 49, 2) / 1200) - 1)

    def score(frequency):
        index = np.rint(frequency * 1024 / FPS).astype(int).clip(0, 512)
        v = np.take_along_axis(spectrum, index, axis=2)
        evidence = np.sqrt(v) * np.minimum(1, frequency * field.duration[:, None, None])
        return np.einsum("bhk,bh->bk", evidence, w), evidence

    comb, evidence = score(f[:, None, :] * PARTIALS[None, :, None])
    plain, _ = score(np.broadcast_to(np.arange(2, 42)[None, None, :], (len(w), len(PARTIALS), 40)))
    index = comb.argmax(axis=1)
    peak = evidence[np.arange(len(w)), :, index]
    support = average(np.minimum(1, peak / 0.08), w)
    return np.sqrt(total), common, comb.max(axis=1), support, comb.max(axis=1) - plain.max(axis=1)


SHAPE = ("mixture_share", "prominent_share", "adjacent_lock", "shape_velocity", "shape_variation")


def shape(field, audio, corrected):
    """Distinguish harmonic phase errors from a single changing loudness."""
    w, window = field.weights, field.window
    body = audio[:, LEAD * HOP : (LEAD + FRAMES) * HOP].reshape(len(w), FRAMES, HOP)
    mass = ((body**2).mean(axis=2) * window).sum(axis=1)
    # A sine of complex envelope amplitude A contributes real power A²/2.
    fraction = field.energy / (EPS + 2 * mass[:, None])
    share = np.sqrt(np.minimum(1, fraction.sum(axis=1)))
    prominent = np.minimum(1, average(np.sqrt(fraction), w))
    norm = corrected / np.sqrt(EPS + field.energy[:, :, None])
    envelope = np.einsum("bht,bh->bt", abs(norm), w)
    steady = norm / (0.22 + 0.78 * envelope[:, None, :])
    # For one oscillator the (h+1)th power of partial h and the hth
    # power of partial h+1 have identical instantaneous frequency.
    phase = steady / (abs(steady) + EPS)
    pair = (phase[:, :-1] ** PARTIALS[None, 1:, None]) * (
        phase[:, 1:].conj() ** PARTIALS[None, :-1, None]
    )
    weights = np.sqrt(w[:, :-1] * w[:, 1:])
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), EPS)
    lock = average(abs(pool(pair, window)), weights)
    delta = steady[:, :, 1:] - steady[:, :, :-1]
    weight = window[:, 1:] * window[:, :-1]
    weight /= np.maximum(EPS, weight.sum(axis=1, keepdims=True))
    velocity = average(np.sqrt(pool(abs(delta) ** 2, weight)), w)
    variance = pool(abs(steady) ** 2, window) - pool(abs(steady), window) ** 2
    variation = average(np.sqrt(np.maximum(0, variance)), w)
    return steady, [share, prominent, lock, velocity, variation]


def motion(field):
    corrected, common, difference = _track(field)
    w, window = field.weights, field.window
    # After removing common motion, a single player's harmonic phase
    # should stay coherent even during wide vibrato.
    lock = abs(pool(corrected, window)) / (EPS + pool(abs(corrected), window))
    stable = pool(abs(corrected), window) / np.sqrt(EPS + field.energy)
    features = [
        field.clean,
        1 / np.maximum(1 / len(PARTIALS), (w * w).sum(axis=1)),
        (w * (PARTIALS % 2)).sum(axis=1),
        common,
        difference,
        average(lock, w),
        average(lock, odd(w)),
        average(lock * stable, w),
        *_modulation(field),
    ]
    return corrected, features
