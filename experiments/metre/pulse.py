"""Find a common pulse, allowing the bass and the beat network to disagree."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import correlate, find_peaks
from scipy.special import expit

from experiments.duet.pulse import FPS, onsets


@dataclass(frozen=True)
class Settings:
    bar_cost: float = 0.70
    smoothness: float = 23.0
    pulse_cost: float = 2.15
    anchor: float = 5.5
    phrase_cues: bool = True
    subdivision: bool = True


DEFAULT = Settings()
# The third pulse in a four-pulse cycle is an optional secondary accent.
# A later pass decides whether that accent should actually start a new bar.
CYCLE = [(m, i) for m in (3, 4) for i in range(m)]
PREV = np.array([CYCLE.index((m, (i - 1) % m)) for m, i in CYCLE])
DOWN = np.array([i == 0 for m, i in CYCLE])
SECONDARY = np.array([m == 4 and i == 2 for m, i in CYCLE])


def _autocorrelation(signal):
    ac = correlate(signal, signal, mode="full", method="fft")[len(signal) - 1 :]
    # The longest candidate lag is 85 frames and we inspect its fourth multiple.
    padded = np.zeros(350)
    padded[: min(len(ac), len(padded))] = ac[: len(padded)]
    return gaussian_filter1d(padded / max(ac[0], 1e-12), 1.6)


def period(hit, accent, attacks):
    """Estimate the tactus in frames by voting across harmonically related lags."""
    a, b, c = map(_autocorrelation, (hit, accent, attacks))
    lag = np.arange(12, 86)
    support = (
        a[lag]
        + 0.28 * a[2 * lag]
        + 0.10 * a[3 * lag]
        + 0.28 * c[lag]
        + 0.08 * c[2 * lag]
        + 0.16 * b[2 * lag]
        + 0.18 * b[3 * lag]
        + 0.15 * b[4 * lag]
    )
    support *= np.exp(-0.15 * np.log(lag / 33) ** 2)
    peaks = find_peaks(support, distance=4)[0]
    if not len(peaks):
        return 33
    # In a near tie, keep the smaller pulse so we can count through a
    # section where the network only marks every other beat.
    near = support[peaks] >= 0.88 * support[peaks].max()
    return int(lag[peaks[near][0]]) if near.any() else 33


def _accents(down, events, target, settings):
    metric = np.where(DOWN, 2.8 * (down[:, None] - settings.bar_cost), -0.25 * down[:, None])
    metric[:, SECONDARY] += 1.25 * (down[:, None] - 0.53)
    metric += np.array([0.04 * (3 - m) for m, _ in CYCLE])

    # The lowest substantial attack of a rolled chord usually carries the
    # accent. Give the returning accompaniment a vote after an extended solo.
    a, b, pitch = events[events[:, 3] == 0, :3].T
    if len(a):
        frames = np.rint(a * FPS).astype(int).clip(0, len(down) - 1)
        bass, restart = np.zeros((2, len(down)))
        weight = np.exp((43 - pitch) * 0.08) * (0.7 + np.clip((b - a) * 2, 0, 0.7))
        np.maximum.at(bass, frames, weight)
        gap = np.diff(a) * FPS / target
        np.maximum.at(restart, frames[1:], np.clip((gap - 4) * 1.5, 0, 10))
        metric[:, DOWN] += 1.65 * (maximum_filter1d(bass, 7).clip(0, 1.6)[:, None] - 0.46)
        if settings.phrase_cues:
            metric[:, DOWN] += maximum_filter1d(restart, 7)[:, None]
    return metric


def track(beat, events, settings=DEFAULT):
    """Decode beat time, period and phase jointly. Events must be time ordered."""
    n = beat.shape[1]
    strength = onsets(beat, events)
    lead = max(0, round(float(events[0, 0]) * FPS))
    end = min(n - 1, round(float(events[:, 1].max()) * FPS))
    if end <= lead:
        raise ValueError("No performance inside the pulse evidence")
    hit, accent = expit(beat)
    target = period(hit, accent, strength)
    periods = np.arange(max(9, int(target * 0.47)), min(99, int(target * 2.18)))
    size = len(periods)
    penalty = settings.smoothness * np.log(periods[:, None] / periods[None, :]) ** 2
    best = penalty.argsort(axis=1)[:, :17]
    transition = -np.take_along_axis(penalty, best, axis=1)
    down = expit(beat[1] + 0.3)
    reward = 3.45 * hit**1.5 + 1.33 * strength
    # Strong, frequent detections support expressive ritardandi. For sparse
    # fast passages, penalize the easy mistake of switching to half speed.
    peaks = find_peaks(hit, height=0.45, distance=int(0.7 * target))[0]
    coverage = np.sum(hit[peaks] ** 1.5) * target / (end - lead)
    sparse = np.clip((0.87 - coverage) * 7, 0, 1)
    fast = np.clip((0.84 - target / FPS) * 6, 0, 1)
    scale = np.where(periods < target, 1, 0.25 + 2.25 * sparse * fast)
    prior = -settings.pulse_cost - settings.anchor * np.log(periods / target) ** 2 * scale
    metric = _accents(down, events, target, settings)

    # Keep one rolling history of scores, plus a small signed backpointer
    # per state. Enough history for the final search and every predecessor.
    history = 128
    score = np.full((history, len(CYCLE), size), -np.inf)
    ancestor = np.zeros((n, len(CYCLE), size), np.int8)
    maximum = np.full((history, len(CYCLE)), -np.inf)
    arg = np.zeros((history, len(CYCLE)), int)
    phase = PREV[:, None, None]
    for i in range(max(lead - 10, 0), min(end + 9, n)):
        previous = (i - periods) % history
        choices = score[previous[:, None], phase, best] + transition
        ptr = choices.argmax(axis=2)
        value = np.take_along_axis(choices, ptr[:, :, None], axis=2)[:, :, 0]
        # A paid reset allows a sudden tempo change at phrase boundaries.
        free = maximum[previous, PREV[:, None]] - 3.8
        pred = np.where(value >= free, best[np.arange(size), ptr], arg[previous, PREV[:, None]])
        value = np.maximum(value, free)
        if i <= lead + 78:
            opening = 2.4 * ((i <= lead + 0.41 * target) + down[i] - 0.7)
            initial = -0.9 * ((i - lead) / target) ** 2 - 0.22 + opening * DOWN[:, None]
            pred = np.where(initial > value, -1, pred)
            value = np.maximum(value, initial)
        row = i % history
        score[row] = (
            value
            + reward[i]
            + prior
            + 0.36 * strength[(i - periods // 2).clip(0)]
            + metric[i, :, None]
        )
        ancestor[i] = pred
        arg[row] = score[row].argmax(axis=1)
        maximum[row] = score[row].max(axis=1)
    tail = np.arange(max(lead, end - 98), min(end + 9, n))
    costs = score[tail % history] - 0.48 * ((end - tail[:, None, None]) / periods) ** 2
    row, j, k = np.unravel_index(costs.argmax(), costs.shape)
    i = tail[row]
    values = []
    while i >= 0 and k >= 0:
        values.append(i)
        m, start = CYCLE[j]
        i, k, j = i - periods[k], ancestor[i, j, k], PREV[j]
    if len(values) < 3:
        raise ValueError("Insufficient pulse evidence")
    return np.array(values[::-1]) / FPS, m, (-start) % m
