"""Measure the local pulse and its subdivisions independently of beat phase."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import stft
from scipy.special import expit

from experiments.conductor.acoustics import FPS
from experiments.metre.pulse import period

PERIODS = np.arange(11, 99)  # 220 ms to almost two seconds at 50 Hz
FFT_SIZE = 2048
HOP = 12


@dataclass
class Tempo:
    frames: np.ndarray
    duration: np.ndarray
    strength: np.ndarray
    binary: np.ndarray
    ternary: np.ndarray
    preferred: float

    def sample(self, t, attr="duration"):
        return np.interp(t, self.frames, getattr(self, attr))

    def elapsed(self, frames):
        """Integrate the estimated tempo in pulses, including fractional pulses."""
        x = self.frames
        progress = np.r_[0, np.cumsum(np.diff(x) * 2 / (self.duration[1:] + self.duration[:-1]))]
        return np.interp(frames, x, progress)


def _spectrum(z, width=6.4):
    # Expected pulse and subdivision frequencies are compared with the
    # local DC level. Sparse attacks also have a strong Fourier magnitude
    # at arbitrary frequencies. Subtract their estimated random-phase floor.
    length = max(HOP, min(len(z), round(width * FPS)))
    signal = np.pad(z, (0, max(0, length - len(z))))
    _, frames, f = stft(signal, nperseg=length, noverlap=length - HOP, nfft=FFT_SIZE)
    m = np.abs(f)
    floor = np.median(m[round(13 / FPS * FFT_SIZE) :], axis=0)
    return frames, np.maximum(m - floor, 0) / (0.025 + m[0])


def _trace(likelihood, activity):
    """Keep octave competitors, allowing a cheaper reset at a silent boundary."""
    penalty = 155 * np.log(PERIODS[:, None] / PERIODS) ** 2
    state = np.zeros(len(PERIODS))
    path = []
    for row, reset in zip(likelihood.T, activity, strict=True):
        prior = state - np.minimum(penalty, 3.8 + 5.2 * reset)
        pred = prior.argmax(axis=1)
        state = row + prior[np.arange(len(state)), pred]
        path.append(pred)
    j = state.argmax()
    steps = []
    for pred in reversed(path):
        steps.append(j)
        j = pred[j]
    return np.array(steps[::-1])


def _resets(e, frames, path):
    """Recover a sustained new pulse when the old octave remains cheaper.

    A train of clear regular beats with repeated downbeats can support
    a large rate change. Preserve subdivision-based estimates through
    conflicting but short runs and switches between thirds and quarters.
    """
    hit, down = expit(e.logits)
    peaks = e.peaks[0]
    strong = peaks[hit[peaks] > 0.8]
    if len(strong) < 7:
        return
    cuts = 1 + np.flatnonzero(abs(np.diff(np.log(np.diff(strong)))) > 0.11)
    for group in np.split(np.arange(len(strong) - 1), cuts):
        if len(group) < 6:
            continue
        times = strong[group[0] : group[-1] + 2]
        dt = np.median(np.diff(times))
        if not PERIODS[0] <= dt <= PERIODS[-1]:
            continue
        if np.sum(down[times] > 0.65) < 2:
            continue
        inside = (frames >= times[0]) & (frames <= times[-1] + dt)
        if not inside.any() or abs(np.log(dt / np.median(PERIODS[path[inside]]))) < np.log(1.6):
            continue
        path[inside] = np.argmin(abs(PERIODS - dt))


def tempo(e):
    on = np.bincount(e.frame(e.notes[:, 0]), minlength=len(e.logits[0])) ** 0.6
    hit, down = expit(e.logits)
    origin = period(hit, down, e.maps[0])
    frames, wave = _spectrum(on)
    _, beats = _spectrum(hit)
    _, accents = _spectrum(down)
    freq = FFT_SIZE / PERIODS[:, None]
    i = np.rint(freq * np.array([1, 2, 3, 4])).astype(int).clip(0, FFT_SIZE // 2)
    one, two, three, four = wave[i.T]
    beat = beats[i[:, 0]]
    bar = np.maximum.reduce([accents[np.rint(freq[:, 0] / k).astype(int)] for k in (2, 3, 4)])
    activity = np.clip(gaussian_filter1d(on, 0.8 * FPS) * 18, 0, 1)
    activity = np.interp(frames, np.arange(len(activity)), activity)
    binary = 1.25 * two + 0.46 * four
    ternary = 1.24 * three
    # A pulse interpretation that explains a continuous run of thirds
    # should survive a transient detector switch to groups of four.
    fit = 0.6 * one + binary + ternary + 0.42 * beat + 0.20 * bar
    score = fit - 2.4 * np.log(PERIODS[:, None] / origin) ** 2
    j = _trace(score, activity)
    _resets(e, frames, j)
    t = np.arange(len(j))
    signal = fit[j, t]
    support = np.clip(signal / 0.97, 0, 1)
    return Tempo(frames, PERIODS[j], support, binary[j, t], ternary[j, t], origin)


def grouping(e, track):
    """Vote for a bar length using confident downbeat-to-downbeat distances."""
    peaks = e.peaks[1]
    strength = e.maps[4, peaks]
    keep = strength > 0.50
    beats = track.elapsed(peaks[keep])
    amp = strength[keep]
    counts = np.array([2, 3, 4])
    score = np.array([0.0, 0.2, 0.5])
    for lag in (1, 2, 3):
        length = beats[lag:] - beats[:-lag]
        weight = amp[lag:] * amp[:-lag]
        delta = (length[:, None] - counts) / 0.22
        score += (weight @ np.exp(-0.5 * delta**2)) / lag
    return tuple(int(k) for k in counts[np.argsort(-score)])
