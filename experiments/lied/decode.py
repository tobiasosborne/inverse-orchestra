"""One path through silences, pitched holds and repeated sung attacks."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from experiments.singing import FPS, PITCH_MIN

from .network import KEYS


@dataclass(frozen=True)
class Settings:
    change: float = 6.0
    attack: float = 4.0
    cut: float = 0.12
    off: float = 0.45
    release: float = 4.0
    minimum: int = 3
    width: int = 5

    def __post_init__(self):
        if not (
            0 <= self.change <= 50
            and 0 <= self.attack <= 25
            and 0 < self.cut <= 1
            and -5 <= self.off <= 5
            and 0 <= self.release <= 50
            and isinstance(self.minimum, int)
            and 1 <= self.minimum <= 10
            and isinstance(self.width, int)
            and 1 <= self.width <= 15
            and self.width % 2 == 1
        ):
            raise ValueError("Invalid event decoding parameters")


def path(evidence, settings):
    """Return hold boundaries and states. State zero means the singer is resting.

    Each candidate either continues or starts after the best earlier state.
    Scoring new holds in one step enforces a minimum duration. A peak in
    the attack posterior can start a second event at the same pitch.
    """
    m = settings.minimum
    n = evidence.shape[1]
    if n < m:
        return []
    obs = np.log(np.maximum(evidence[: KEYS + 1], 1e-6)).astype(float)
    obs[0] += settings.off
    new = np.full_like(obs, -settings.change)
    new[0] = -settings.release
    if settings.attack:
        onset = evidence[KEYS + 1 : 2 * KEYS + 1]
        peak = maximum_filter1d(onset, settings.width, axis=-1, mode="nearest")
        bonus = settings.attack * np.log((onset + 0.003) / (settings.cut + 0.003))
        bonus = np.where(peak > onset, np.minimum(-0.35, bonus), bonus)
        new[1:] = np.maximum(-settings.change, bonus)
    obs = obs.T
    dwell = np.vstack([np.zeros((1, KEYS + 1)), np.cumsum(obs, axis=0)])
    jump = dwell[m:] - dwell[:-m] + new.T[: n - m + 1]
    transition = np.zeros((n, KEYS + 1), bool)
    states = np.zeros(n, int)
    values = np.full(n, -np.inf)
    score = dwell[m].copy()
    states[m - 1] = score.argmax()
    values[m - 1] = score[states[m - 1]]
    for t in range(m, n):
        score += obs[t]
        alternative = values[t - m] + jump[t - m + 1]
        transition[t] = alternative > score
        score = np.maximum(score, alternative)
        states[t] = score.argmax()
        values[t] = score[states[t]]
    end = n
    t = n - 1
    k = states[t]
    holds = []
    while t >= 0:
        if transition[t, k]:
            start = t - m + 1
            holds.append((start, end, k))
            end = start
            t -= m
            k = states[t]
        else:
            t -= 1
    holds.append((0, end, k))
    return holds[::-1]


def decode(evidence, settings, seconds=None):
    pitch = np.zeros(evidence.shape[1], np.float32)
    notes = []
    for i, k, state in path(evidence, settings):
        if state == 0:
            continue
        key = state - 1 + PITCH_MIN
        pitch[i:k] = key
        confidence = float(evidence[state, i:k].mean())
        end = k / FPS if seconds is None else min(k / FPS, seconds)
        notes.append((i / FPS, end, key, confidence))
    return pitch, np.array(notes, float).reshape(-1, 4)
