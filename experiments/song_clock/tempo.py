"""Estimate local physical pulse periods using several musical vocabularies."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, stft

from .evidence import FPS

HOP = 12
PERIODS = np.arange(16, 108)
SUNG = {
    0.25: 0.43,
    1 / 3: 0.50,
    0.5: 0.92,
    0.75: 0.58,
    1: 1.0,
    1.5: 0.80,
    2: 0.93,
    3: 0.70,
    4: 0.60,
}
CHORD = {0.5: 0.57, 1.0: 1.0, 1.5: 0.53, 2.0: 0.91, 3.0: 0.62, 4.0: 0.69}
PULSE = {0.5: 0.73, 1.0: 1.0, 1.5: 0.32, 2.0: 0.69, 3.0: 0.35, 4.0: 0.30}
BAR = {1.0: 0.28, 2.0: 0.79, 3.0: 1.0, 4.0: 1.0, 5.0: 0.40, 6.0: 0.56, 8.0: 0.41}


@dataclass
class Tempo:
    frames: np.ndarray
    support: np.ndarray
    strength: np.ndarray
    pause: np.ndarray

    def trace(self, center):
        ratio = np.log(PERIODS[:, None] / PERIODS)
        cost = 115 * ratio**2
        scores = self.support - 0.46 * np.log(PERIODS / (center * FPS)) ** 2
        value = scores[0]
        path = []
        for row, quiet in zip(scores[1:], self.pause[1:], strict=True):
            candidates = value - np.minimum(cost, 5.5 - 3.1 * quiet)
            prev = candidates.argmax(1)
            value = row + candidates[np.arange(len(prev)), prev]
            path.append(prev)
        selected = [value.argmax()]
        for prev in reversed(path):
            selected.append(prev[selected[-1]])
        return gaussian_filter1d(PERIODS[np.array(selected[::-1])].astype(float), 1.2)


def _votes(frames, at, duration, weight, values):
    """Reward an observed interval explained by one simple musical value."""
    strength = np.zeros((len(frames), len(PERIODS)))
    if not len(duration):
        return strength
    keep = (duration > 0.13) & (duration < 8.0)
    t = np.rint(at[keep] / HOP).astype(int).clip(0, len(frames) - 1)
    dt = duration[keep, None]
    scale = np.sqrt(0.080**2 + (0.105 * dt) ** 2)
    likelihood = np.zeros((len(dt), len(PERIODS)))
    for length, w in values.items():
        error = (dt - PERIODS * length / FPS) / scale
        likelihood = np.maximum(likelihood, w * np.exp(-0.5 * error**2))
    w = weight[keep]
    np.add.at(strength, t, w[:, None] * likelihood)
    mass = np.bincount(t, w, minlength=len(frames))
    sigma = 3.1 * FPS / HOP
    return gaussian_filter1d(strength, sigma, axis=0) / (
        0.07 + gaussian_filter1d(mass, sigma)[:, None]
    )


def _links(frames, signal, values, floor):
    peaks = find_peaks(signal, distance=11, height=floor)[0]
    pairs = np.minimum(signal[peaks[1:]], signal[peaks[:-1]])
    return _votes(frames, 0.5 * (peaks[1:] + peaks[:-1]), np.diff(peaks) / FPS, pairs, values)


def _rhythm(frames, signal):
    # The onset spectrum supports activity at both beat and subdivision
    # levels without requiring the pulse phase to be known in advance.
    n_fft = 2048
    length = min(len(signal), 9 * FPS)
    _, _at, x = stft(signal, nperseg=length, noverlap=length - HOP, nfft=n_fft)
    magnitude = abs(x)
    frequency = n_fft / PERIODS

    def strength(mult):
        z = magnitude[np.rint(frequency * mult).astype(int)]
        return np.maximum(0, z / (0.02 + magnitude[0]) - 0.12)

    total = strength(1) + 0.72 * strength(2) + 0.32 * strength(3)
    return total[:, : len(frames)].T


def distribution(e):
    frames = np.arange(0, len(e.beat), HOP)
    vocal = e.rows[e.rows[:, 3] > 0]
    dt = vocal[:, 1] - vocal[:, 0]
    sung = _votes(frames, FPS * (vocal[:, 0] + 0.5 * dt), dt, vocal[:, 5], SUNG)
    group = e.onset + 0.45 * e.bass + 0.55 * e.harmony
    changed = _links(frames, group, CHORD, 0.68)
    pulses = _links(frames, e.beat, PULSE, 0.38)
    bars = _links(frames, e.down, BAR, 0.42)
    texture = _rhythm(frames, group + 0.8 * e.solo + 0.8 * e.beat)
    score = 0.9 * sung + 0.55 * changed + 0.81 * pulses + 0.90 * bars + 1.25 * texture
    strength = np.clip((score.max(1) - np.median(score, axis=1)) / 0.95, 0.1, 1.0)
    return Tempo(frames, score, strength, e.rest[frames])
