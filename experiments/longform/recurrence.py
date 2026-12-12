"""Look for similar bar-sized gestures at different tempi in one performance."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.conductor.acoustics import FPS


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 0.01)


def _voices(e):
    """Octave-tolerant chroma with extra emphasis on the outer registers."""
    a, b, p = e.notes[:, :3].T
    i, j = e.frame(a), e.frame(b)
    pitch = np.rint(p).astype(int) % 12
    low, high = np.quantile(p, [0.30, 0.70])

    def voice(weight):
        on = np.zeros_like(e.chroma, dtype=np.float32)
        np.add.at(on, (i, pitch), weight)
        changes = on.copy()
        np.add.at(changes, (j, pitch), -weight)
        profile = changes.cumsum(0) + 7 * on
        return _unit(gaussian_filter1d(profile, 4.5, axis=0))

    bass = np.exp(-np.maximum(0, (p - low) / 8))
    top = np.exp(-np.maximum(0, (high - p) / 8))
    return _unit(np.column_stack([voice(w) for w in [bass, top, np.ones_like(p)]]))


def _context(e, chroma, t, p, sign):
    # Seven pulses on either side provide the harmonic context of each
    # boundary. Sample in local pulses so a tempo change is permissible.
    where = t[:, None] + p[:, None] * (sign * np.arange(0.25, 7.25, 0.25))
    return _unit(chroma[e.frame(where)].reshape(len(t), -1))


@dataclass
class Echo:
    start: float
    stop: float
    other_start: float
    other_stop: float
    similarity: float
    pulses: float
    confidence: float


def matches(e, tempo, meter):
    """Find single-bar correspondences by chroma and surrounding context."""
    peaks = e.peaks[1]
    strength = e.maps[4, peaks]
    t = peaks[strength > 0.55] / FPS
    if len(t) < 6:
        return []
    p = tempo.sample(t * FPS) / FPS
    q = tempo.elapsed(t * FPS)
    start, stop = [], []
    for k in range(len(t)):
        first, end = np.searchsorted(q, q[k] + np.array([0.72, 1.70]) * meter)
        start.extend([k] * (end - first))
        stop.extend(range(first, end))
    if not start:
        return []
    lo, hi = np.array(start), np.array(stop)
    chroma = _voices(e)
    before, after = (_context(e, chroma, t, p, j) for j in (-1, 1))
    u = t[lo, None] + (t[hi, None] - t[lo, None]) * np.arange(0, 1, 0.05)
    centre = _unit(chroma[e.frame(u)].reshape(len(lo), -1))
    duration = q[hi] - q[lo]
    eligible = np.flatnonzero(abs(np.log(duration / meter)) < np.log(1.34))
    if not len(eligible):
        return []
    # Bound peak memory also when the detector fires on every beat.
    events = []
    left, right = before[lo[eligible]], after[hi[eligible]]
    regular = centre[eligible]
    for index in range(0, len(lo), 128):
        chunk = slice(index, index + 128)
        score = (
            before[lo[chunk]] @ left.T + after[hi[chunk]] @ right.T + centre[chunk] @ regular.T
        ) / 3
        score[abs(t[lo[chunk], None] - t[lo[eligible]]) < 15] = -1
        for row, j in enumerate(score.argmax(axis=1)):
            value = float(score[row, j])
            if value < 0.58:
                continue
            k, ref = index + row, eligible[j]
            # Require both a reasonably strong match and reasonably
            # regular timing on the other occurrence.
            margin = np.clip((value - 0.58) * 6, 0, 1)
            trust = margin * np.exp(-3.0 * np.log(duration[ref] / meter) ** 2)
            events.append(
                Echo(t[lo[k]], t[hi[k]], t[lo[ref]], t[hi[ref]], value, duration[k], trust)
            )
    return events


def cues(e, tempo, meter, echoes):
    """Downbeat votes and a local duration correction for a stretched bar."""
    weight = np.zeros(e.maps.shape[1])
    shift = np.zeros_like(weight)
    peak = np.zeros_like(weight)
    for z in echoes:
        a, b = e.frame([z.start, z.stop])
        peak[[a, b]] = np.maximum(peak[[a, b]], z.confidence)
        # A near-static sustained pitch is a weak harmonic landmark.
        if (
            len(np.unique(e.notes[(e.notes[:, 0] >= z.start) & (e.notes[:, 0] < z.stop), 2] % 12))
            < 3
        ):
            continue
        ratio = z.pulses / meter
        if not 1.20 < ratio < 1.62:
            continue
        # A long return of the same harmony can be two normal bars.
        # Require a quiet hold and a second, shorter, matching gesture.
        if z.stop - z.start < 1.12 * (z.other_stop - z.other_start):
            continue
        hits = np.flatnonzero(e.maps[0, a:b] > 0.35)
        gap = np.diff(np.r_[0, hits, b - a]).max()
        if gap < 0.95 * tempo.sample((a + b) / 2):
            continue
        support = z.confidence * (0.5 + 0.5 * np.clip(gap / tempo.preferred - 1, 0, 1))
        if support > weight[a:b].mean():
            shift[a:b] = (b - a) / meter
            weight[a:b] = support
    return gaussian_filter1d(peak, 1.2) * 3, shift, weight, repeated_tone(e, tempo, meter)


def repeated_tone(e, tempo, meter):
    """Estimate spacing across sparse repetitions of a single tone.

    Require successive nearly isolated intervals. A repeated pattern can
    establish its own pace during a ritardando. For an isolated long gap
    count the periods supported by its neighbours instead.
    """
    t, _, pitch = e.notes[:, :3].T
    # The first member of an attack cluster carries its time. Disallow
    # chords with other pitches when estimating an isolated period.
    boundaries = np.r_[0, 1 + np.flatnonzero(np.diff(t) > 0.115)]
    times = t[boundaries]
    hi = np.maximum.reduceat(pitch, boundaries)
    lo = np.minimum.reduceat(pitch, boundaries)
    durations = np.diff(times)
    if len(durations) < 2:
        return []
    p = tempo.sample(times[:-1] * FPS) / FPS
    single = hi == lo
    repeated = single[:-1] & single[1:] & (lo[:-1] == lo[1:])
    usable = repeated & (durations > 0.65 * meter * p) & (durations < 5 * meter * p)
    hits = np.flatnonzero(usable)
    chains = np.split(hits, np.flatnonzero(np.diff(hits) != 1) + 1)
    cues = []
    for group in chains:
        if len(group) < 2:
            continue
        dt = durations[group]
        nominal = meter * p[group]
        base = (
            np.median(dt[dt < 1.65 * nominal])
            if (dt < 1.65 * nominal).any()
            else np.median(nominal)
        )
        counts = np.maximum(1, np.rint(dt / base)).astype(int)
        # One slower repeat can be followed by a sudden tempo reset.
        for j, k in enumerate(group):
            number = counts[j]
            if j and dt[j] < 1.4 * dt[j - 1] / counts[j - 1]:
                number = 1
            if abs(np.log(dt[j] / (nominal[j] * number))) < 0.62:
                cues.append((float(times[k]), float(times[k + 1]), int(meter * number)))
    return cues
