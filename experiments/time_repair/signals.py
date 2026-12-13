"""Projecting asynchronous attacks and detector peaks onto competing count grids."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.special import expit

from experiments.conductor.acoustics import FPS, evidence
from experiments.metre_rank.phrases import rows

from .lattice import LOG_RATE, STEPS

BINS = 24


@dataclass
class Cues:
    notes: np.ndarray
    beat: np.ndarray
    down: np.ndarray
    peaks: tuple
    attacks: np.ndarray
    accent: np.ndarray
    attack_time: np.ndarray


def measure(d, attacks):
    notes = rows(attacks)
    e = evidence(d, notes)
    logits = expit(e.logits)
    _on, bass, _, beat, down, _, entry, novelty = e.maps
    peaks = []
    for y in logits:
        ii = find_peaks(y, height=0.15, distance=7)[0]
        peaks.append((ii / FPS, y[ii]))
    onset, end = notes[:, :2].T
    # Merge chord attacks, but do not alter the attack ledger.
    heads = [0]
    for i, t in enumerate(onset):
        if t - onset[heads[-1]] > 0.064:
            heads.append(i)
    ix = np.array(heads)
    count = np.diff(np.r_[ix, len(notes)])
    centers = np.add.reduceat(onset, ix) / count
    level = np.sqrt(count)
    lengths = np.maximum.reduceat(end - onset, ix)
    index = e.frame(centers)
    harmonic = maximum_filter1d(novelty, 7)[index]
    salience = (
        0.45 * bass[index]
        + 0.75 * entry[index]
        + 0.60 * harmonic
        + 0.50 * np.sqrt(np.minimum(1.5, lengths))
        + 0.15 * level
    )
    return Cues(notes, beat, down, tuple(peaks), level, salience, centers)


def _votes(coordinates, weight, size):
    index = np.rint(coordinates * BINS).astype(int)
    valid = (index >= 0) & (index < size)
    return np.bincount(index[valid], weight[valid], minlength=size)


def _near(x, width=0.14):
    return np.exp(-0.5 * ((x - np.rint(x)) / width) ** 2)


def _periodic(x, period, spread=0.18):
    return _near(x / period, spread / period)


def emission(cues, clock, origin, step, n, width):
    """Compute each possible arc's evidence on the same physical time span."""

    def phase(times):
        return (clock.position(times) - origin) / step

    size = n * BINS
    pulse, bar = [_votes(phase(t), w, size) for t, w in cues.peaks]
    attack = _votes(phase(cues.attack_time), cues.attacks, size)
    accent = _votes(phase(cues.attack_time), cues.accent, size)

    # Normalize by nearby density, allowing an exposed line to contribute
    # even when the ensemble elsewhere is much larger.
    def normalize(x):
        mass = gaussian_filter1d(x.reshape(n, BINS).sum(1), 5)
        return x / np.repeat(np.maximum(1, mass), BINS)

    attack, accent = normalize(attack), normalize(accent)
    pulse = normalize(pulse)
    t = clock.time(origin + np.arange(size) * step / BINS)
    b = np.interp(t * FPS, np.arange(len(cues.beat)), cues.beat)
    data = np.column_stack((pulse, bar, attack, accent, b))
    period = np.diff(clock.time(origin + np.arange(n + 1) * step))
    trend = gaussian_filter1d(np.log(period), 1.0)
    center = _center(period)
    confidence = np.average(np.exp(-0.5 * ((trend - center) / 0.16) ** 2), weights=period)

    def cost(rate):
        broad = np.exp(-0.5 * ((trend - rate - center) / 0.32) ** 2)
        peak = np.exp(-0.5 * ((trend - rate - center) / 0.16) ** 2)
        return 1 - broad - confidence * peak

    raw_cost = cost(0)
    raw_lag = _lag_profile(attack, 1, n)
    rewards = np.full((n, len(STEPS), width), -np.inf)
    # Each candidate may begin on any count in the bar. Score all phases
    # jointly by applying small, shared filters to the same observations.
    phase0 = np.arange(width)
    for k, (m, out) in enumerate(STEPS):
        if m > n:
            continue
        pos = np.arange(BINS * m) * out / (BINS * m)
        full = pos[:, None] + phase0
        down = _periodic(full, width, 0.18)
        if width in (4, 6, 8, 12):
            down += 0.30 * _periodic(full - width / 2, width, 0.18)
        onset = 0.65 * _near(pos, 0.13) + 0.67 * _near(2 * pos, 0.16) + 0.16 * _near(3 * pos, 0.14)
        cue = 0.65 * _near(pos, 0.14)
        precision = np.zeros(len(pos))
        precision[np.rint(np.arange(out) * len(pos) / out).astype(int)] = 1.05 * m / out
        # Rows at prospective pulse times supply precision. Terms at heard
        # peak times supply recall. Missing extra pulses earn no reward.
        gain = np.broadcast_to(
            np.column_stack((cue, np.zeros_like(cue), onset, np.zeros_like(cue), precision))[
                :, :, None
            ],
            (len(pos), 5, width),
        ).copy()
        gain[:, 1, :] = 1.65 * down
        gain[:, 3, :] = 0.68 * down + 0.18 * np.cos(2 * np.pi * full / width)
        segment = np.lib.stride_tricks.sliding_window_view(data, (m * BINS, 5))[::BINS, 0]
        values = segment.reshape(n - m + 1, -1) @ gain.reshape(-1, width)
        if k:
            lag = _lag_profile(attack, out / m, n)
            contrast = lag - raw_lag
            bias = 0.9 * (raw_cost - cost(LOG_RATE[k]))
            bias = np.where(bias > 0, bias * np.clip(1 + 2 * contrast, 0.15, 1), bias)
            # A broad tempo distribution makes the global mode a poor
            # guide. In a rubato passage weight the played rhythm instead.
            stability = np.clip((confidence - 0.32) / 0.34, 0.10, 1)
            bonus = np.r_[0, np.cumsum(stability * bias + 1.65 * contrast)]
            values += (bonus[m:] - bonus[:-m])[:, None]
            values -= m * (0.275 + 0.34 * abs(LOG_RATE[k] / np.log(2)))
        rewards[: n - m + 1, k] = values
    return rewards


def _lag_profile(attack, ratio, n):
    """Normalized local periodicity of played attacks, independent of the beat net."""
    delay = round(BINS / ratio)
    x = gaussian_filter1d(attack, 1.35)
    x = x - gaussian_filter1d(x, BINS * 2.0)
    y = np.roll(x, delay)
    y[:delay] = 0.0
    inner = (x * y).reshape(n, BINS).sum(1)
    power = (x * x + y * y).reshape(n, BINS).sum(1) / 2.0
    return gaussian_filter1d(inner, 4) / np.maximum(0.008, gaussian_filter1d(power, 4))


def _center(period):
    """Weighted by physical duration so inserted beats do not select their own tempo."""
    lp = np.log(period)
    sorted_idx = lp.argsort()
    cumulative = period[sorted_idx].cumsum()
    center = lp[sorted_idx[np.searchsorted(cumulative, cumulative[-1] / 2)]]
    return center


def evidence_margin(cues, clock, start, unit, left, right, arcs):
    """Check pulse occupancy and phase independently of the tempo regularizer."""
    a, b = clock.time(start + unit * np.array([left, right]))
    # Include the following attack's anticipations in the next segment only.
    old = np.array([left] + [arc.end for arc in arcs])
    new = np.r_[0, np.cumsum([STEPS[arc.state, 1] for arc in arcs])]

    def positions(t):
        span = t[(t >= a) & (t < b)]
        return (clock.position(span) - start) / unit

    on = positions(cues.attack_time)
    beats = positions(cues.peaks[0][0])

    def fit(raw, shown):
        anchors = clock.time(start + unit * np.interp(np.arange(shown[-1]), shown, raw))

        def concentration(events):
            if not len(events):
                return 0.0
            phase = np.interp(events, raw, shown)
            return np.cos(2 * np.pi * phase).mean()

        beat_precision = np.interp(anchors * FPS, np.arange(len(cues.beat)), cues.beat).mean()
        if len(on):
            i = np.searchsorted(cues.attack_time, anchors)
            before = cues.attack_time[np.maximum(0, i - 1)]
            after = cues.attack_time[np.minimum(len(cues.attack_time) - 1, i)]
            error = np.minimum(abs(before - anchors), abs(after - anchors))
            occupied = np.mean(np.exp(-0.5 * (error / 0.065) ** 2))
        else:
            occupied = 0.0
        return 0.60 * concentration(on) + 0.65 * occupied, 0.35 * concentration(
            beats
        ) + 0.75 * beat_precision

    first = fit(old, old - left)
    proposed = fit(old, new)
    return tuple(float(x - y) for x, y in zip(proposed, first))
