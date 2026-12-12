"""Pulse proposals from elastic paths and paths ending on an audio cut."""

import numpy as np
from scipy.signal import find_peaks
from scipy.special import expit

from experiments.metre.pulse import _autocorrelation, period, track
from experiments.metre.score import interpret
from experiments.quartet.clock import pulse_paths

from .acoustics import FPS, layers


def periods(e):
    """Keep distinct local maxima and octave rivals of the main pulse."""
    on, _, _, _, _, _, _, _ = e.maps
    hit, down = expit(e.logits)
    base = period(hit, down, on)
    x = np.arange(11, 86)
    a, b, c = map(_autocorrelation, (hit, down, on))
    strength = (
        a[x]
        + 0.34 * a[2 * x]
        + 0.47 * c[x]
        + 0.14 * c[2 * x]
        + 0.23 * (b[2 * x] + b[3 * x] + b[4 * x])
    )
    strength *= np.exp(-0.2 * np.log(x / 28) ** 2)
    peaks = find_peaks(strength)[0]
    choices = x[peaks[np.argsort(-strength[peaks])]]
    targets = [base]
    for v in [round(base / 2), 2 * base, *choices]:
        if 11 <= v <= 85 and min(abs(np.log(v / np.array(targets)))) > 0.17:
            targets.append(v)
        if len(targets) >= 4:
            break
    return targets


def elastic(e, target):
    """A phase-free Viterbi path to challenge the joint beat/bar estimate.

    State is the last inter-pulse interval. A small bank of nearby tempi
    handles rubato, with a second transition available for a tempo reset.
    """
    on, bass, _, _, _, _, entry, _ = e.maps
    hit, down = expit(e.logits)
    start, stop = e.frame([e.notes[0, 0], e.notes[:, 1].max()])
    intervals = np.arange(max(8, round(target * 0.57)), min(108, round(target * 1.84) + 1))
    width = len(intervals)
    penalty = 19 * np.log(intervals[:, None] / intervals) ** 2
    near = penalty.argsort(axis=1)[:, :13]
    cost = np.take_along_axis(penalty, near, axis=1)
    prior = 5.8 * np.log(intervals / target) ** 2
    attack = np.tanh(1.05 * on + 0.18 * bass)
    reward = 3.3 * hit**1.4 + 0.55 * down + 1.65 * attack - 1.85

    frames = np.arange(max(0, start - 9), min(stop + 8, len(hit)))
    score = np.full((len(frames) + 108, width), -np.inf)
    path = np.full((len(frames), width), -1, np.int16)
    maximum = np.full(len(score), -np.inf)
    best = np.zeros(len(score), int)
    rows = np.arange(width)
    for k, i in enumerate(frames):
        prev = k + 108 - intervals
        choices = score[prev[:, None], near] - cost
        j = choices.argmax(axis=1)
        value = choices[rows, j]
        free = maximum[prev] - 3.6 + min(1.8, entry[i])
        ptr = np.where(free > value, best[prev], near[rows, j])
        value = np.maximum(value, free)
        if i < start + target:
            initial = -1.6 * ((i - start) / target) ** 2
            ptr = np.where(initial > value, -1, ptr)
            value = np.maximum(initial, value)
        mid = attack[(i - intervals // 2).clip(0)]
        result = value + reward[i] - prior + 0.4 * mid
        score[k + 108], path[k] = result, ptr
        best[k + 108] = result.argmax()
        maximum[k + 108] = result[best[k + 108]]
    tail = np.arange(max(0, len(frames) - 108), len(frames))
    result = score[tail + 108] - 0.55 * ((frames[tail, None] - stop) / intervals) ** 2
    j, m = np.unravel_index(result.argmax(), result.shape)
    k = tail[j]
    chosen = []
    while k >= 0 and m >= 0:
        chosen.append(frames[k])
        k, m = k - intervals[m], path[k, m]
    return np.array(chosen[::-1]) / FPS


def free_paths(e):
    """Joint phase path first, followed by competing ungrouped pulse paths."""
    notes = layers(e.notes)
    if e.stop - e.start > 0.5:
        try:
            t, count, phase = track(e.logits, notes)
        except ValueError:
            pass
        else:
            reading = interpret(e.logits, notes, t, count, phase)
            yield "joint", reading.beats, reading
            if len(t) != len(reading.beats) or not np.array_equal(t, reading.beats):
                yield "raw", t, None
    for target in periods(e):
        t = elastic(e, target)
        if len(t) >= 2:
            yield "elastic", t, None


def cut_paths(e):
    """Compare exact counts only if sound near both edges suggests a cut."""
    duration = e.length - e.start
    if duration < 1 or duration > 48 or e.start > 0.6 or e.length - e.stop > 0.65:
        return
    # The existing quartet warper consumes 100 Hz maps. Neither input
    # ensemble nor the number of measures is needed.
    x = np.arange(e.maps.shape[1]) / FPS
    t = np.arange(round(e.length * 100) + 1) / 100
    maps = np.array([np.interp(t, x, row) for row in e.maps[:6]])
    data = (*e.notes[:, :3].T, e.length, e.start, maps)
    counts = range(max(2, int(np.ceil(duration / 1.45))), int(duration / 0.215) + 1)
    yield from pulse_paths(data, counts).values()
