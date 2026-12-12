"""Variable rate pulse inference and a common bar interpretation for a long duet."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit

FPS = 50


@dataclass
class Reading:
    beats: np.ndarray
    meter: tuple
    phase: int
    count: int

    @property
    def down(self):
        return self.beats[self.phase :: self.count]

    @property
    def quarters(self):
        return 4 * self.meter[0] / self.meter[1] / self.count


def onsets(beat, events):
    a = events[:, 0]
    index = np.rint(a * FPS).astype(int).clip(0, beat.shape[1] - 1)
    strength = np.where(events[:, 3] == 1, 1.3, 1 + np.clip((55 - events[:, 2]) / 28, 0, 1))
    notes = np.bincount(index, weights=strength, minlength=beat.shape[1])
    return np.tanh(2.2 * gaussian_filter1d(notes, 1.15))


def chain(beat, events):
    """Semi-Markov path through beat time, period and phase for three possible meters."""
    n = beat.shape[1]
    strength = onsets(beat, events)
    lead = max(0, round(float(events[:, 0].min()) * FPS))
    end = min(n - 1, round(float(events[:, 1].max()) * FPS))
    periods = np.arange(11, 99)
    size = len(periods)
    penalty = 26 * np.log(periods[:, None] / periods[None, :]) ** 2
    best = penalty.argsort(axis=1)[:, :17]
    transition = -np.take_along_axis(penalty, best, axis=1)
    down, hit = expit(beat[1] + 0.3), expit(beat[0])
    reward = 3.45 * hit + 1.33 * strength
    prior = -1.52 - 0.26 * np.log(periods / 29) ** 2
    labels = [(m, i) for m in (2, 3, 4) for i in range(m)]
    prev = np.array([labels.index((m, (i - 1) % m)) for m, i in labels])
    is_down = np.array([i == 0 for m, i in labels])
    # Phase-specific downbeat support can disambiguate a missing interior beat.
    metric = np.where(is_down, 2.4 * (down[:, None] - 0.43), -0.62 * down[:, None])
    metric += np.array([0.008 * (m - 3) for m, _ in labels])
    score = np.full((n + 100, len(labels), size), -np.inf)
    ancestor = np.zeros((n, len(labels), size), np.int16)
    mx = np.full((n + 100, len(labels)), -np.inf)
    arg = np.zeros((n + 100, len(labels)), int)
    phase = prev[:, None, None]
    for i in range(max(lead - 10, 0), min(end + 9, n)):
        previous = i + 100 - periods
        choices = score[previous[:, None], phase, best] + transition
        ptr = choices.argmax(axis=2)
        value = np.take_along_axis(choices, ptr[:, :, None], axis=2)[:, :, 0]
        free = mx[previous, prev[:, None]] - 2.9
        pred = np.where(value >= free, best[np.arange(size), ptr], arg[previous, prev[:, None]])
        value = np.maximum(value, free)
        if i <= lead + 78:
            initial = -0.58 * ((i - lead) / periods) ** 2 - 0.22
            pred = np.where(initial > value, -1, pred)
            value = np.maximum(value, initial)
        # Allow note values at the half beat without forcing a faster pulse.
        score[i + 100] = (
            value
            + reward[i]
            + prior
            + 0.36 * strength[(i - periods // 2).clip(0)]
            + metric[i, :, None]
        )
        ancestor[i] = pred
        arg[i + 100] = score[i + 100].argmax(axis=1)
        mx[i + 100] = score[i + 100].max(axis=1)
    tail = np.arange(max(lead, end - 98), min(end + 9, n))
    costs = score[tail + 100] - 0.48 * ((end - tail[:, None, None]) / periods) ** 2
    row, j, k = np.unravel_index(costs.argmax(), costs.shape)
    i = tail[row]
    values = []
    while i >= 0 and k >= 0:
        values.append(i)
        m, start = labels[j]
        i, k, j = i - periods[k], ancestor[i, j, k], prev[j]
    if len(values) < 3:
        raise ValueError("Insufficient pulse evidence")
    return np.array(values[::-1]) / FPS, m, (-start) % m


def infer(beat, events):
    times, count, phase = chain(beat, events)
    subdivisions = np.interp(events[:, 0], times, np.arange(len(times))) % 1
    ternary = np.mean(abs(3 * subdivisions - np.round(3 * subdivisions)) < 0.17)
    binary = np.mean(abs(2 * subdivisions - np.round(2 * subdivisions)) < 0.12)
    meter = (count, 4)
    if ternary - binary > 0.11 and count in (2, 3):
        meter = (3 * count, 8)
    return Reading(times, meter, phase, count)
