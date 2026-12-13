"""Segmental dynamic programming on an incoming musical clock."""

from dataclasses import dataclass

import numpy as np

# Consume m old counts, emit n new ones. The first state leaves time unchanged.
STEPS = np.array(
    [
        (1, 1),
        (2, 1),
        (1, 2),
        (3, 2),
        (2, 3),
        (4, 3),
        (3, 4),
        (5, 4),
        (4, 5),
        (6, 5),
        (5, 6),
        (3, 1),
        (1, 3),
    ]
)
LOG_RATE = np.log(STEPS[:, 1] / STEPS[:, 0])


@dataclass
class Arc:
    index: int
    state: int
    phase: int

    @property
    def end(self):
        return self.index + int(STEPS[self.state, 0])


@dataclass
class Path:
    arcs: list[Arc]
    best: float
    forward: np.ndarray
    backward: np.ndarray
    trans: np.ndarray
    reward: np.ndarray

    def margin(self, left, right):
        """Forbid edits over an interval and reoptimize both flanks and phase."""
        width = self.reward.shape[2]
        phases = np.arange(width)
        before = (self.forward[left] + self.trans[left, :, 0, None]).max(axis=0)
        fixed = np.zeros(width)
        for i in range(left, right):
            fixed += self.reward[i, 0, (phases + i - left) % width]
        after = self.backward[right, 0, (phases + right - left) % width]
        return max(0.0, float(self.best - np.max(before + fixed + after)))


def transitions(period):
    """Reward undoing a sudden discontinuity but cap its influence at a hold."""
    delta = LOG_RATE[None, :] - LOG_RATE[:, None]
    old = np.diff(np.log(period))[:, None, None]
    new = old - delta
    continuity = 2.4 * (np.exp(-((new / 0.34) ** 2)) - np.exp(-((old / 0.34) ** 2)))
    cost = 1.65 * (delta != 0) + 0.65 * abs(delta / np.log(2))
    table = np.zeros((len(period) + 1, len(delta), len(delta)))
    table[0] = -cost
    table[1:-1] = continuity - cost
    return table


def solve(period, reward, opening, terminal):
    """A state records the last rate and position modulo one measure."""
    n, k, width = reward.shape
    trans = transitions(period)
    forward = np.full((n + 1, k, width), -np.inf)
    links = np.zeros((n + 1, k, width), np.int16)
    forward[0, 0] = opening
    consume, emit = STEPS.T
    states = np.arange(k)[:, None]
    phase = np.arange(width)
    previous = (phase[None, :] - emit[:, None]) % width
    for i in range(n):
        bank = forward[i, :, None, :] + trans[i, :, :, None]
        pred = bank.argmax(0)
        value = bank[pred, states, phase] + reward[i]
        keep = consume <= n - i
        ii = states[keep]
        edge = i + consume[keep, None]
        forward[edge, ii, phase] = value[ii, previous[keep]]
        links[edge, ii, phase] = pred[ii, previous[keep]]
    end = forward[n] + terminal
    j, ph = np.unravel_index(end.argmax(), end.shape)
    best = float(end[j, ph])
    i = n
    steps = []
    while i:
        prior = links[i, j, ph]
        ph = int((ph - emit[j]) % width)
        i -= int(consume[j])
        steps.append(Arc(int(i), int(j), ph))
        j = prior
    backward = np.full_like(forward, -np.inf)
    backward[n] = terminal
    following = (phase[None, :] + emit[:, None]) % width
    for i in reversed(range(n)):
        keep = consume <= n - i
        value = np.full((k, width), -np.inf)
        value[keep] = (
            reward[i, keep] + backward[i + consume[keep, None], states[keep], following[keep]]
        )
        backward[i] = (trans[i, :, :, None] + value[None, :, :]).max(axis=1)
    return Path(steps[::-1], best, forward, backward, trans, reward)


def corroboration(period, left, right, ratio):
    """Measure how much of the proposed rate shift is visible at its edges."""
    scale = np.log(ratio)
    if abs(scale) < 0.02:
        return 0.0
    z = np.log(period)
    scores = []
    for i, axis in [(left, 1), (right, -1)]:
        if i == 0 or i == len(z):
            continue
        samples = []
        for w in (1, 3, 6):
            w = min(right - left, w)
            a = np.median(z[max(0, i - w) : i])
            b = np.median(z[i : min(len(z), i + w)])
            samples.append(axis * (b - a) / scale)
        scores.append(float(np.median(samples)))
    return min(scores, key=lambda s: abs(1 - s), default=0.0)
