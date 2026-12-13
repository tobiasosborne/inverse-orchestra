"""Find musically supported times without trusting the intervening beat count."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..evidence import FPS
from ..follow import Policy, follow
from ..tempo import PERIODS, distribution


@dataclass
class Anchors:
    frames: np.ndarray
    raw: np.ndarray
    location: np.ndarray
    strength: np.ndarray
    quarter: np.ndarray
    inside: np.ndarray


def trajectory(tempo, pull):
    first = tempo.trace(0.95)
    # A plateau of very long notes gives poor information about the
    # fundamental. Prefer nearby tempi supported in the rest of the take.
    pivot = float(np.median(first).clip(0.68 * FPS, 1.30 * FPS))
    cost = pull * np.log(PERIODS / pivot) ** 2
    steady = replace(tempo, support=tempo.support - cost)
    return steady, pivot / FPS


def _thin(frames, strength, location):
    """Choose a sparse ordered set of arrivals, allowing unmarked bridges."""
    pos = location[frames]
    score = np.full(len(pos), -np.inf)
    score[0] = 0
    prev = np.zeros(len(pos), int)
    for j in range(1, len(pos)):
        start = max(0, j - 14)
        sep = pos[j] - pos[start:j]
        # A weak internal cue can remain a soft subdivision instead of
        # forcing a new integer pulse. Keep longer bridges through rests.
        cost = 0.85 * np.log(np.maximum(0.1, sep) / 3.4) ** 2 + 0.75 * np.maximum(0, sep - 6) ** 2
        value = score[start:j] - cost
        i = int(value.argmax())
        score[j] = value[i] + strength[frames[j]] - 2.55
        prev[j] = i + start
    path = [len(frames) - 1]
    while path[-1]:
        path.append(prev[path[-1]])
    return frames[path[::-1]]


def anchors(e, pull=0.50):
    tempo = distribution(e)
    steady, center = trajectory(tempo, pull)
    path = follow(e, steady, Policy(center=center, lock=16.0, smooth=23.0, bar=0.55, meters=(3, 4)))
    if len(path.frames) < 3:
        raise ValueError("Too few pulse landmarks")
    frames = np.arange(len(e.onset))
    tau = np.interp(frames, tempo.frames, steady.trace(center))
    position = np.r_[0, np.cumsum(2 / (tau[:-1] + tau[1:]))]
    voice = e.solo
    concurrence = np.sqrt(voice * e.onset)
    inside = e.onset + 0.86 * voice + 0.42 * e.harmony + 0.28 * e.release
    quarter = inside + 0.46 * concurrence + 0.64 * e.bass + 1.6 * e.beat + 0.95 * e.down
    accent = 0.85 * e.bass + 1.4 * e.harmony + 0.6 * e.phrase + 0.28 * e.velocity + 0.6 * e.onset
    strength = 1.7 * e.down + 0.5 * e.beat + accent + 0.38 * voice + 0.26 * concurrence
    strength = maximum_filter1d(strength, 5)
    grid = _thin(path.frames, strength, position)
    return Anchors(grid, path.frames, position, strength, quarter, inside)
