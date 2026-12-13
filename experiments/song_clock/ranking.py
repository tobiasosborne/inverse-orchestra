"""Rescore pulse paths using the same evidence, including the line to be sung."""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import find_peaks

from .evidence import FPS
from .tempo import PERIODS, SUNG


def fit(times, signal):
    """Agreement of a proposed pulse with detector peaks in seconds."""
    peaks = find_peaks(signal, distance=10, height=0.22)[0]
    if not len(times) or not len(peaks):
        return 0.0
    at = peaks / FPS
    closest = np.searchsorted(times, at)
    error = np.minimum(
        abs(at - times[np.maximum(0, closest - 1)]),
        abs(at - times[np.minimum(len(times) - 1, closest)]),
    )
    recall = np.average(np.exp(-0.5 * (error / 0.085) ** 2), weights=signal[peaks])
    observed = maximum_filter1d(signal, 5)
    precision = np.mean(np.interp(times * FPS, np.arange(len(observed)), observed))
    return float(2 * recall * precision / max(1e-8, recall + precision))


def mean(values, weight):
    return float(np.sum(values * weight) / max(1e-6, np.sum(weight)))


def phase(x):
    def on_grid(k):
        offset = k * x
        return np.exp(-0.5 * ((offset - np.rint(offset)) / 0.14) ** 2)

    return 0.44 * on_grid(1) + 0.46 * on_grid(2) + 0.10 * on_grid(3)


def lexical(duration):
    out = np.zeros_like(duration)
    for value, prob in SUNG.items():
        out = np.maximum(
            out, prob * np.exp(-0.5 * ((duration - value) / (0.085 + 0.12 * value)) ** 2)
        )
    return out


def evaluate(e, tempo, clock, path):
    span = np.diff(path.frames)
    index = np.searchsorted(tempo.frames, (path.frames[1:] + path.frames[:-1]) / 2)
    ability = tempo.support[index.clip(0, len(tempo.frames) - 1)]
    period = np.searchsorted(PERIODS, span).clip(0, len(PERIODS) - 1)
    response = ability[np.arange(len(ability)), period]
    residual = np.maximum(0, ability.max(1) - response)
    on, off, _, v, velocity, confidence = e.rows.T
    duration = off - on
    w = confidence * np.clip(duration / 0.42, 0.1, 1) * np.clip(velocity / 80, 0.65, 1.3)
    q = clock.position(on)
    lengths = clock.position(off) - q
    voice = w * v
    ensemble = w * (1 - v)
    tempo_cost = np.mean(residual.clip(0, 1.2))
    slope = np.mean(np.minimum(abs(np.diff(np.log(span))), 0.6)) if len(span) > 1 else 0
    bar = clock.time(clock.bars[int(bool(clock.pickup)) : -1])
    pulses = clock.beats
    level = np.median(np.diff(clock.times) / np.diff(clock.quarters))
    count = max(1, len(clock.meters))
    changes = sum(a != b for a, b in zip(clock.meters, clock.meters[1:]))
    candidate = e.frame(bar)
    offbeat = e.frame(pulses)
    accent = e.harmony + 0.4 * e.phrase + 0.3 * e.bass
    advantage = (
        float(accent[candidate].mean() - accent[offbeat].mean())
        if len(bar) and len(pulses)
        else 0.0
    )
    return {
        "beat": 1.55 * fit(pulses, e.beat),
        "downbeat": 1.65 * fit(bar, e.down),
        "cadence": 0.48 * advantage,
        "vocal_attacks": 1.20 * mean(phase(q), voice),
        "vocal_values": 1.10 * mean(lexical(lengths), voice),
        "accompaniment": 1.30 * mean(phase(q), ensemble),
        "ensemble_values": 0.37 * mean(lexical(lengths), ensemble),
        "timing": -0.92 * float(tempo_cost) - 0.72 * float(slope),
        "quarter_pace": -0.30 * float(np.log(level / 0.95) ** 2),
        "signature_cost": -0.42 * changes / count,
        "first": -0.12 * min(2, abs(clock.times[0] - e.first) / level),
    }
