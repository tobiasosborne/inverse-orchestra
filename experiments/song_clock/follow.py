"""Joint pulse and meter inference with explicit stretched intervals."""

from dataclasses import dataclass

import numpy as np

from .evidence import FPS


@dataclass(frozen=True)
class Policy:
    center: float = 0.95
    switch: float = 2.45
    lock: float = 15.0
    smooth: float = 25.0
    bar: float = 1.0
    vocal: float = 1.0
    held: float = 1.0
    mercy: float = 0.0
    meters: tuple = (2, 3, 4, 5, 6)


@dataclass
class Path:
    frames: np.ndarray
    meter: np.ndarray
    phase: np.ndarray
    utility: float
    held: np.ndarray
    policy: Policy


def _states(policy):
    meters = np.repeat(policy.meters, policy.meters)
    phase = np.concatenate([np.arange(g) for g in policy.meters])
    start = np.flatnonzero(phase == 0)
    end = np.cumsum(policy.meters) - 1
    # Stay in the current signature cheaply. A switch is possible only
    # at a complete bar and carries no fixed minimum dwell time.
    switch = policy.switch * (1 - np.eye(len(policy.meters)))
    prior = 0.17 * (meters == 5) + 0.095 * (meters == 6) + 0.025 * (meters == 2)
    return meters, phase, start, end, switch, prior


def follow(e, tempo, policy=Policy()):
    reference = tempo.trace(policy.center)
    m, phase, start, end, switch, penalty = _states(policy)
    active = len(m)
    periods = np.unique(np.r_[np.arange(12, 86), np.arange(86, 120, 2), np.arange(120, 176, 4)])
    size = len(periods)
    # A banded acceleration model plus a separate transition on a reset.
    difference = policy.smooth * np.log(periods[:, None] / periods) ** 2
    near = np.argsort(difference, axis=1)[:, :13]
    cost = np.take_along_axis(difference, near, axis=1)
    target = np.interp(np.arange(len(e.beat)), tempo.frames, reference)
    certainty = np.interp(np.arange(len(e.beat)), tempo.frames, tempo.strength)
    first = max(0, round(e.first * FPS) - 6)
    last = min(len(e.beat), round(e.rows[-1, 0] * FPS) + 10)
    if last - first < 12:
        raise ValueError("Insufficient musical span")
    head = target[first]
    begin = round(e.first * FPS)
    begin_cost = 0.85 * (phase != 0) + 0.07 * (m - phase) * (phase != 0)
    activity = 1.0 * e.onset + 0.85 * e.solo * policy.vocal + 0.35 * e.harmony
    coincident = np.sqrt(e.onset * e.solo) * policy.vocal
    main = (
        activity
        + 0.22 * coincident
        + 0.24 * e.bass
        + 0.14 * e.release
        + 2.3 * e.beat
        + 0.42 * e.down
    )
    accent = policy.bar * (
        2.70 * e.down
        + 2.6 * e.harmony
        + 0.75 * e.bass
        + 0.62 * e.phrase
        + 0.28 * e.velocity
        + 0.18 * coincident
        + 0.40 * e.onset
        + 0.40 * e.release
    )
    offsets = (phase == 0) * 1.0 + 0.20 * ((phase * 2 == m) & (m >= 4))
    boundary = policy.bar * ((phase == 0) * 2.36 + 0.32 * ((phase * 2 == m) & (m >= 4))) + penalty
    radius = int(periods[-1]) + 1
    history = np.full((radius, size, active), -1e18)
    best = np.full((radius, active), -1e18)
    predecessor = np.zeros((radius, active), int)
    pointer = np.zeros((last - first, size, active), np.int16)
    duration = np.arange(size)[:, None]
    state = np.arange(active)
    # Low activity between successive attacks permits an extended physical
    # beat. Preserve the tempo prior when the orchestra keeps articulating.
    supported = np.clip(activity + 0.8 * e.beat, 0, 1)
    integral = np.r_[0.0, np.cumsum(supported)]
    sustain = np.zeros((last - first, size), bool)
    for t in range(first, last):
        j = t - first
        prev = (j - periods) % radius
        x = history[prev[:, None], near] - cost[:, :, None]
        arg = x.argmax(axis=1)
        val = x[duration, arg, state]
        pred = near[duration, arg]
        mid = (t - periods // 2).clip(0)
        observed = (integral[max(0, t - 6)] - integral[(t - periods + 6).clip(0)]) / np.maximum(
            1, periods - 12
        )
        scale = np.log(periods / target[mid])
        hold = (
            policy.held
            * np.clip((0.22 - observed) / 0.18, 0, 1)
            * np.clip((scale - 0.19) / 0.30, 0, 1)
        )
        sustain[j] = hold > 0.5
        reset = 3.0 - 1.6 * e.rest[t] - 1.4 * hold - 0.65 * e.phrase[t]
        held_before = sustain[(j - periods).clip(0)[:, None], predecessor[prev]]
        free = best[prev] - np.maximum(0.50, reset[:, None] - policy.mercy * held_before)
        ptr = np.where(free > val, predecessor[prev], pred)
        val = np.maximum(free, val)
        # Decide the new meter only at the first beat of the bar.
        choices = val[:, end, None] - switch
        which = end[choices.argmax(axis=1)]
        previous = np.tile(state - 1, (size, 1))
        previous[:, start] = which
        value = val[duration, previous]
        link = ptr[duration, previous] * active + previous
        if t < begin + 0.86 * head:
            lag = (t - begin) / head
            initial = -begin_cost[None, :] - 2.3 * abs(lag) - 3.5 * (lag < -0.18)
            link = np.where(initial > value, -1, link)
            value = np.maximum(value, initial)
        # Score onsets explained as within-beat subdivisions, allowing
        # either a binary or a ternary division on each physical interval.
        one = (t - periods // 3).clip(0)
        two = (t - 2 * periods // 3).clip(0)
        binary = 0.58 * activity[mid]
        triplets = 0.30 * (activity[one] + activity[two]) - 0.055
        subdivision = np.maximum(binary, triplets)
        tempo_cost = (5.0 + policy.lock * certainty[mid]) * scale**2
        tempo_cost = (1 - hold) * tempo_cost + hold * (0.85 + 0.80 * scale**2)
        step = main[t] - 1.55 + subdivision - tempo_cost
        out = value + step[:, None] + (accent[t] * offsets - boundary)[None, :]
        row = j % radius
        history[row] = out
        pointer[j] = link
        best[row] = out.max(axis=0)
        predecessor[row] = out.argmax(axis=0)
    tail = np.arange(max(0, last - first - radius + 1), last - first)
    score = (
        history[tail % radius]
        - 0.8 * ((tail + first - (last - 10)) / target[last - 1])[:, None, None] ** 2
    )
    k, p, s = np.unravel_index(score.argmax(), score.shape)
    value = float(score[k, p, s])
    j = tail[k]
    items = []
    while j >= 0:
        link = int(pointer[j, p, s])
        items.append((j + first, m[s], phase[s], sustain[j, p]))
        j -= periods[p]
        if link < 0:
            break
        p, s = divmod(link, active)
    frames, meters, off, holds = map(np.asarray, zip(*items[::-1]))
    return Path(frames, meters, off, value, holds, policy)
