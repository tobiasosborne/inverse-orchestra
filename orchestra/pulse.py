"""Variable-tempo pulse decoding and metre inference from audio evidence."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.special import expit

FPS = 50
Q = 12  # ticks per quarter, exact for triplet eighths and sixteenths


@dataclass
class Grid:
    times: np.ndarray
    bars: np.ndarray
    tuplets: set
    unit: int = 4

    def tick(self, t):
        return np.interp(t, self.times, np.arange(len(self.times)) * Q)

    def time(self, tick):
        return np.interp(tick, np.arange(len(self.times)) * Q, self.times)

    def slots(self):
        return np.array(
            [
                j * Q + k
                for j in range(len(self.times) - 1)
                for k in range(0, Q, 4 if j in self.tuplets else 3)
            ]
            + [(len(self.times) - 1) * Q]
        )


def pulse_path(beat, salience):
    """Semi-Markov maximum-score path through (frame, preceding interval).
    Reward note attacks on the beat and subdivisions. Penalise relative
    acceleration, while permitting occasional octave jumps in the pulse.
    """
    n = len(beat)
    periods = np.arange(15, 62)
    nper = len(periods)
    # Precompute the admissible predecessors for every tempo.
    cost = 58 * np.log(periods[:, None] / periods[None, :]) ** 2
    cost = np.minimum(
        cost, 4.2 + 40 * (abs(np.log(periods[:, None] / periods[None, :])) - np.log(2)) ** 2
    )
    prev = cost.argsort(1)[:, :17]
    transition = -np.take_along_axis(cost, prev, axis=1)
    prior = -0.97 - 0.85 * np.log(periods / 31) ** 2
    attack = gaussian_filter1d(salience, 1.0)
    beatprob = expit(beat + 0.35)
    reward = 2.85 * beatprob + 1.24 * attack
    v = np.full((n + 62, nper), -np.inf)
    path = np.zeros((n, nper), np.int16)
    sal = np.pad(attack, (62, 0))
    idx = np.arange(nper)
    for i in range(n):
        best = v[i + 62 - periods[:, None], prev] + transition
        ptr = best.argmax(1)
        val = best[idx, ptr]
        if i < 62:
            val = np.where(i < periods, -0.45 * (i / periods) ** 2, val)
        v[i + 62] = val + prior + reward[i] + 0.37 * sal[i + 62 - periods // 2]
        path[i] = prev[idx, ptr]
    # End after the last complete beat in the recording.
    t = np.arange(max(0, n - 61), n)
    tail = v[t + 62] - np.where((n - 1 - t[:, None]) < periods, 0, 1e4)
    i, k = np.unravel_index(tail.argmax(), tail.shape)
    i = t[i]
    out = []
    while i >= 0:
        out.append(i)
        i, k = i - periods[k], path[i, k]
    return np.array(out[::-1])


def downbeats(times, accent, down):
    """Viterbi over bar boundaries with 2, 3 or 4 pulses. Discourage changes."""
    n = len(times)
    meters = np.array([2, 3, 4])
    score = np.full((n + 5, 3), -np.inf)
    ptr = np.full((n + 5, 3), -1, int)
    prior = np.array([-0.27, -0.11, 0])
    signal = down + 0.32 * accent
    for i in range(n):
        for k, m in enumerate(meters):
            # Cost of missing a strong downbeat inside a proposed bar.
            r = signal[i] - 0.42 - 0.36 * down[i + 1 : i + m].sum() + prior[k]
            if i < m:
                score[i, k] = r - 0.25 * i
            for prev in range(3):
                j = i - meters[prev]
                if j < 0:
                    continue
                q = score[j, prev] - 6.2 * (prev != k) + r
                if q > score[i, k]:
                    score[i, k], ptr[i, k] = q, prev
    ends = np.arange(n)[:, None] + meters
    i, k = np.unravel_index(np.where(ends >= n, score[:n], -np.inf).argmax(), (n, 3))
    bars = [i + meters[k]]
    while i >= 0:
        bars.append(i)
        if ptr[i, k] < 0:
            break
        k = ptr[i, k]
        i -= meters[k]
    return list(reversed(bars))


def make_grid(beat, events):
    if not events:
        raise ValueError("No pitched events to engrave")
    a = np.array([e.start for e in events])
    c = np.array([e.confidence for e in events])
    t = np.rint(a * FPS).astype(int).clip(0, beat.shape[1] - 1)
    sal = np.bincount(t, weights=c, minlength=beat.shape[1])
    sal = np.log1p(gaussian_filter1d(sal, 1.3) * 4.0)
    ids = pulse_path(beat[0], sal)
    # Trim non-musical heads and tails. Extend the grid by extrapolation if needed.
    if len(ids) < 2:
        ids = np.array([t.min(), t.min() + 30])
    step0, step1 = np.diff(ids)[[0, -1]]
    while ids[0] > t.min() + 3:
        ids = np.r_[ids[0] - step0, ids]
    while ids[-1] < max(e.end for e in events) * FPS:
        ids = np.r_[ids, ids[-1] + step1]
    ids = ids[max(0, np.searchsorted(ids, t.min() + 4) - 2) :]
    ids = ids[: max(2, 1 + np.searchsorted(ids, max(e.end for e in events) * FPS))]
    clip = ids.clip(0, len(sal) - 1)
    down = maximum_filter1d(expit(beat[1] + 0.5), size=7)[clip]
    down = 2.8 * down - 1.0
    bars = downbeats(ids, sal[clip], down)
    while len(bars) > 2 and ids[bars[1]] <= t.min() + 4:
        bars.pop(0)
    if ids[bars[0]] > t.min() + 4:
        bars.insert(0, bars[0] - (bars[1] - bars[0]))
    ibeg, iend = bars[0], bars[-1]
    times = (
        np.r_[
            ids[0] + np.arange(ibeg, 0) * step0,
            ids,
            ids[-1] + np.arange(1, iend - len(ids) + 2) * step1,
        ][max(0, ibeg) :]
        / FPS
    )
    bars = (np.asarray(bars) - ibeg) * Q
    # The heard pulse may be a half note in a fast duple passage.
    # Infer a common unit per run, preserving bar boundaries and local rubato.
    spans = np.diff(bars) // Q
    boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(spans)), len(spans)]
    factor = np.ones(len(times) - 1, int)
    pos = np.interp(a, times, np.arange(len(times)))
    for i, j in itertools.pairwise(boundaries):
        if spans[i] != 2:
            continue
        left, right = bars[i] // Q, bars[j] // Q
        sub = pos[(pos >= left) & (pos < right)] % 1
        period = np.median(np.diff(times[left : right + 1]))
        fine = np.sum(abs(abs(sub - 0.5) - 0.25) < 0.067)
        if period >= 0.59 and len(sub) > 4 and fine >= 0.09 * len(sub):
            factor[left:right] = 2
    newticks = np.r_[0, factor.cumsum()]
    bars = newticks[bars // Q] * Q
    times = np.interp(np.arange(newticks[-1] + 1), newticks, times)
    # Compare triplet and binary quantization per pulse. Require actual
    # offbeats at both thirds to pay the price of an isolated tuplet.
    pos = np.interp(a, times, np.arange(len(times)))
    fractions = pos % 1
    votes = (
        abs(fractions * 4 - np.rint(fractions * 4)) / 4
        - abs(fractions * 3 - np.rint(fractions * 3)) / 3
    ) * c
    ix = pos.astype(int)
    support = np.bincount(ix, weights=votes, minlength=len(times))
    left = np.bincount(ix, weights=(abs(fractions - 1 / 3) < 0.055) * c, minlength=len(times))
    right = np.bincount(ix, weights=(abs(fractions - 2 / 3) < 0.055) * c, minlength=len(times))
    trip = np.flatnonzero((support > 0.058) & (left > 0.32) & (right > 0.32))
    return Grid(times, bars, set(trip.tolist()))
