"""Variable-period pulse paths conditioned on local rhythmic evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.special import expit

from experiments.conductor.acoustics import FPS


@dataclass(frozen=True)
class Settings:
    lock: float = 25
    smooth: float = 24
    pulse_cost: float = 1.9
    bar: float = 1.9
    sparse: float = 4.0
    subdivisions: bool = True
    echo: float = 3.2
    holds: float = 0.8
    isolated: float = 1.0


@dataclass
class Path:
    time: np.ndarray
    meter: int
    phase: int
    value: float


def _evidence(e):
    on, bass, off, _, _, _, entry, novelty = e.maps
    beat, down = expit(e.logits)
    hit = np.tanh(on + 0.2 * bass)
    main = 3.2 * beat**1.4 + 1.35 * hit + 0.17 * np.tanh(off)
    note = 0.48 * np.tanh(bass) + 0.3 * novelty + 0.6 * np.tanh(entry)
    return hit, main, down, note


def follow(e, tempo, meter, settings=Settings(), cues=None):
    """Viterbi over frame, last period and beat within a bar.

    The carrier-period prior follows the local pulse spectrum when it is
    strong. With very little evidence the interval prior relaxes to permit
    a ritardando. A reset is possible at each pulse for a fixed cost.
    """
    fps = FPS
    low = max(8, int(np.min(tempo.duration) * 0.55))
    high = min(128, int(np.max(tempo.duration) * 2.05) + 1)
    intervals = np.arange(low, high)
    width = len(intervals)
    penalty = settings.smooth * np.log(intervals[:, None] / intervals) ** 2
    near = penalty.argsort(axis=1)[:, :15]
    cost = np.take_along_axis(penalty, near, axis=1)
    hit, main, down, note = _evidence(e)
    frame = np.arange(len(hit))
    anchor = tempo.sample(frame)
    confidence = tempo.sample(frame, "strength")
    binary = tempo.sample(frame, "binary")
    ternary = tempo.sample(frame, "ternary")
    ratio = ternary / (0.25 + binary + ternary)
    weight = settings.sparse + settings.lock * confidence**2
    if cues is not None:
        peak, shift, weight_of_hold, repeated = cues
        note += settings.echo * peak
        amount = np.clip(settings.holds * weight_of_hold, 0, 1)
        anchor += amount * (shift - anchor)
        weight *= 1 - 0.5 * amount
        for a, b, count in repeated:
            i, j = e.frame([a, b])
            middle = np.rint(np.linspace(i, j, count + 1)).astype(int)
            main[middle] += settings.isolated * 1.2
            anchor[i:j] += settings.isolated * ((j - i) / count - anchor[i:j])
            weight[i:j] += 18 * settings.isolated
    # A reset is cheaper near a cadence, measured by an amplitude dip
    # or by missing subdivision evidence.
    quiet = minimum_filter1d(gaussian_filter1d(hit, 7), size=31)
    reset = 2.8 + np.minimum(1.0, quiet * 6) + confidence

    first, last = e.frame([e.notes[0, 0], np.max(e.notes[:, 1])])
    start = max(0, first - 8)
    stop = min(len(hit), last + 7)
    size = 2 * high
    score = np.full((size, meter, width), -np.inf)
    best = np.zeros((size, meter), int)
    mx = np.full((size, meter), -np.inf)
    prior = np.full((stop - start, meter, width), -1, np.int16)
    row = np.arange(width)
    phase = (np.arange(meter) - 1) % meter
    hit = np.pad(hit, (high, 0))
    early = round(0.66 * anchor[first])
    for i in range(start, stop):
        previous = (i - intervals) % size
        moves = score[previous[:, None], phase[:, None, None], near] - cost
        j = moves.argmax(axis=2)
        value = moves[np.arange(meter)[:, None], row, j]
        free = mx[previous, phase[:, None]] - reset[i]
        pred = np.where(free > value, best[previous, phase[:, None]], near[row, j])
        value = np.maximum(value, free)
        if i < first + early:
            initial = np.full((meter, 1), -3.2 * ((i - first) / anchor[first]) ** 2)
            initial[0] += 1.45 * down[i] + 0.45
            pred = np.where(initial > value, -1, pred)
            value = np.maximum(initial, value)
        step = intervals / anchor[i]
        local = main[i] - settings.pulse_cost - weight[i] * np.square(np.log(step))
        if settings.subdivisions:
            half = hit[i + high - intervals // 2]
            thirds = 0.5 * (hit[i + high - intervals // 3] + hit[i + high - (2 * intervals) // 3])
            local += 0.67 * (half + ratio[i] * (thirds - half))
        value += local - 0.28 * down[i]
        value[0] += settings.bar * (down[i] - 0.48) + note[i] - 0.28
        k = i % size
        prior[i - start] = pred
        score[k] = value
        best[k] = value.argmax(axis=1)
        mx[k] = value.max(axis=1)

    tail = np.arange(max(start, stop - high), stop)
    costs = score[tail % size] - 0.6 * ((tail[:, None, None] - last) / intervals) ** 2
    r, h, j = np.unravel_index(costs.argmax(), costs.shape)
    i = tail[r]
    path = []
    while i >= start and j >= 0:
        path.append(i)
        phase = h
        i, h, j = i - intervals[j], (h - 1) % meter, prior[i - start, h, j]
    return Path(np.asarray(path[::-1]) / fps, meter, int((-phase) % meter), float(costs.max()))
