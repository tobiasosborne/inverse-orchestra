"""Estimate a carrier pulse without interpreting its speed as a written unit."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, find_peaks
from scipy.special import expit

from experiments.chamber_meter.evidence import prepare
from experiments.conductor.clock import interpolate

FPS = 50


@dataclass
class Pulse:
    times: np.ndarray
    tag: str
    strength: float

    def position(self, seconds):
        return interpolate(seconds, self.times, np.arange(len(self.times)))

    def time(self, positions):
        return interpolate(positions, np.arange(len(self.times)), self.times)


def observations(d, events):
    acoustic, notes, _ = prepare(d, events)
    logits = np.asarray(acoustic["beat"], float)
    if (
        logits.ndim != 2
        or logits.shape[0] != 2
        or logits.shape[1] < 10
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Expected finite 50 Hz beat and downbeat logits")
    beat, bar = expit(logits)
    idx = np.rint(notes[:, 0] * FPS).astype(int).clip(0, len(beat) - 1)
    attacks = np.sqrt(np.bincount(idx, minlength=len(beat)))
    signals = np.stack((beat, bar, attacks))
    return notes, signals


def periods(signals):
    ac = []
    for z in gaussian_filter1d(signals, 0.9, axis=1):
        a = z - z.mean()
        v = correlate(a, a)[len(a) - 1 :][:400]
        ac.append(np.pad(v / max(1e-8, v[0]), (0, 400 - len(v))))
    beat, bar, on = ac
    x = np.arange(10, 78)
    score = (
        1.6 * beat[x]
        + 0.50 * beat[2 * x]
        + 0.7 * on[x]
        + 0.30 * on[2 * x]
        + 0.12 * on[3 * x]
        + 0.2 * bar[x]
        + 0.30 * bar[2 * x]
        + 0.14 * bar[3 * x]
        + 0.15 * bar[4 * x]
    )
    score *= np.exp(-0.32 * np.log(x / 27) ** 2)
    peaks = find_peaks(score)[0]
    if not len(peaks):
        return [(25, 0.0)]
    order = peaks[np.argsort(-score[peaks])]
    return [(int(x[i]), float(score[i])) for i in order]


def entrance(notes, period):
    # Short, isolated sounds before an entrance need not belong to the music.
    onset = notes[:, 0]
    n = min(len(onset) - 1, np.searchsorted(onset, onset[0] + 0.16))
    if (
        n <= 3
        and n + 4 < len(onset)
        and onset[n] - onset[0] >= max(1.2, period * 1.5)
        and onset[n] - notes[:n, 1].max() >= max(0.6, period * 0.60)
    ):
        return n
    return 0


def follow(notes, signals, target):
    """Dynamic programming over inter-pulse duration with a stable tempo prior."""
    beat, bar, on = signals
    reward = 1.9 * beat + 1.7 * bar + 0.94 * np.tanh(3.2 * gaussian_filter1d(on, 1.25))
    first = max(0, round(notes[0, 0] * FPS) - 4)
    last = min(len(on), round(notes[-1, 0] * FPS) + 6)
    if first >= last:
        raise ValueError("No observations inside carrier evidence")
    d = np.arange(max(6, int(0.65 * target)), int(1.49 * target) + 1)
    # Retain near intervals. Penalize sudden changes as well as cumulative drift.
    local = 50 * np.log(d / target) ** 2
    previous = 25 * np.log(d[:, None] / d) ** 2
    near = previous.argsort(axis=1)[:, :11]
    cost = np.take_along_axis(previous, near, axis=1)
    length = last - first
    score = np.full((length + d[-1], len(d)), -1e20)
    links = np.zeros((length, len(d)), np.int16)
    row = np.arange(len(d))
    for k in range(length):
        choices = score[(k - d)[:, None], near] - cost
        pred = choices.argmax(1)
        value = choices[row, pred]
        arg = near[row, pred]
        if k < target:
            arg = np.where(value < 0, -1, arg)
            value = np.maximum(0, value)
        score[k] = value - local + reward[first + k] - 0.8
        links[k] = arg
    tail = np.arange(max(0, length - target), length)
    i, j = np.unravel_index(score[tail].argmax(), (len(tail), len(d)))
    k = tail[i]
    path = []
    while k >= 0 and j >= 0:
        path.append(first + k)
        k, j = k - d[j], links[k, j]
    if len(path) < 2:
        path = [first + target, first]
    return np.array(path[::-1]) / FPS


def paths(notes, signals, limit=3):
    strengths = periods(signals)
    n = entrance(notes, strengths[0][0] / FPS)
    active = notes[n:]
    found = []
    for period, score in strengths:
        if found and (len(found) >= limit or score < 0.17 * strengths[0][1]):
            break
        if any(abs(np.log(period / p)) < 0.17 for p in found):
            continue
        found.append(period)
        yield active, Pulse(follow(active, signals, period), "period", score)
