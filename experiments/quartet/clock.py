"""Variable-pulse grid hypotheses for a quartet excerpt, independent of notation labels."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.special import expit

# Several tactus levels can lead to the same written bar. The classifier
# compares them before settling on a clock, including very slow and fast music.
METERS = {
    (3, 4): (1, 3, 6, 12),
    (4, 4): (1, 2, 4, 8, 16),
    (2, 4): (1, 2, 4, 8),
    (3, 8): (1, 3, 6),
    (6, 8): (2, 3, 6, 12),
    (9, 8): (3, 9),
    (6, 4): (2, 3, 6, 12),
    (5, 4): (5, 10),
}
FPS = 100


@dataclass
class Path:
    meter: tuple
    bars: int
    times: np.ndarray

    @property
    def bar(self):
        return 4 * self.meter[0] / self.meter[1]

    @property
    def length(self):
        return self.bar * self.bars

    @property
    def ppq(self):
        return (len(self.times) - 1) / self.length

    def position(self, seconds):
        return np.interp(seconds, self.times, np.arange(len(self.times))) / self.ppq

    def time(self, position):
        return np.interp(np.asarray(position) * self.ppq, np.arange(len(self.times)), self.times)


def attacks(d):
    m = d["meta"]
    keep = (d["repair"] > 0) & (m[:, 1] - m[:, 0] >= 0.05)
    if not keep.any():
        raise ValueError("No repaired attacks")
    cols = np.flatnonzero(keep)
    return cols[np.argsort(m[cols, 0], kind="stable")]


def summary(d):
    """Continuous salience functions at 10 ms for pulse and accent evaluation."""
    idx = attacks(d)
    m = d["meta"][idx]
    a, b, p = m[:, :3].T.astype(float)
    length = float(d["seconds"])
    env = d["env"].astype(float)
    active = np.flatnonzero(env > 0.08 * np.quantile(env, 0.90))
    start = max(0, min(a[0], active[0] / 50 if len(active) else 0))
    if length - start < 1:
        raise ValueError("Excerpt too short to fit a clock")
    n = round(FPS * length) + 1
    t = np.arange(n) / FPS
    on = np.zeros(n)
    bass = np.zeros(n)
    off = np.zeros(n)
    energy = np.interp(t, np.arange(len(env)) / 50, env)
    weight = np.clip(d["repair"][idx], 0.35, 1)
    onset = np.rint(a * FPS).astype(int).clip(0, n - 1)
    np.add.at(on, onset, weight)
    np.add.at(bass, onset, weight * expit((np.quantile(p, 0.25) - p + 1) / 2))
    np.add.at(off, np.rint(b * FPS).astype(int).clip(0, n - 1), weight)
    on, bass, off = [
        np.log1p(8 * gaussian_filter1d(v, 3.2, mode="constant")) for v in [on, bass, off]
    ]
    z = maximum_filter1d(d["beat"].astype(float), 3, axis=1)
    beat, down = [np.interp(t, np.arange(z.shape[1]) / 50, expit((v + 1.25) * 0.95)) for v in z]
    energy = gaussian_filter1d(energy, 3)
    energy /= max(1e-8, np.quantile(energy, 0.95))
    maps = np.stack([on, bass, off, beat, down, energy])
    return a, b, p, length, start, maps


def pulse_paths(data, counts):
    """Viterbi over continuous warps of grids of different lengths.

    Each layer represents one pulse. Positions are relative to the evenly
    spaced clock. Neighbor transitions penalize abrupt departures from its rate.
    The terminal pulse can fall in a final rest.
    """
    _, _, _, end, start, maps = data
    on, bass, off, beat, down, _ = maps
    anchor = 1.85 * on + 0.45 * bass + 0.28 * off + 2.35 * beat + 0.45 * down
    weak = 0.84 * on + 0.48 * beat
    shifts = np.arange(-22, 23) * 0.05
    steps = shifts[:, None] - shifts
    change = 0.5 * (steps / 0.134) ** 2
    state = np.arange(len(shifts))
    out = {}
    for n in counts:
        p = (end - start) / n
        at = start + (np.arange(n + 1)[:, None] + shifts) * p
        pos = np.rint(FPS * at).astype(int)
        evidence = anchor[pos.clip(0, len(anchor) - 1)]
        evidence[-1] = 0
        # The halfway attack matters, but may be silent or syncopated.
        evidence[:-1] += weak[
            np.rint((pos[1:] + pos[:-1]) * 0.5).astype(int).clip(0, len(anchor) - 1)
        ]
        evidence[(at < 0) | (at > end)] = -1e5
        score = evidence[0] - 0.5 * (shifts / 0.115) ** 2
        old = []
        for row in evidence[1:]:
            move = score - change
            prev = move.argmax(axis=1)
            score = move[state, prev] + row
            old.append(prev)
        score -= 0.5 * (shifts / 0.16) ** 2
        last = score.argmax()
        path = [last]
        for table in reversed(old):
            path.append(table[path[-1]])
        times = at[np.arange(n + 1), path[::-1]]
        if np.all(np.diff(times) > 0.04):
            out[n] = times
    return out


def candidates(summary_data):
    seconds = summary_data[3] - summary_data[4]
    by_n = {}
    for meter, groups in METERS.items():
        for bars in range(2, 19):
            spq = seconds / (bars * (4 * meter[0] / meter[1]))
            if not 0.13 <= spq <= 2.6:
                continue
            for pulses in groups:
                n = bars * pulses
                if 0.235 <= seconds / n <= 1.38:
                    by_n.setdefault(n, []).append((meter, bars))
    paths = pulse_paths(summary_data, sorted(by_n))
    return [Path(meter, bars, values) for n, values in paths.items() for meter, bars in by_n[n]]


def rhythm_features(data, paths):
    """Pulse support, subdivision clarity, notation cost and cross-player accent contrast."""
    a, b, p, end, start, maps = data
    anchors = []
    for z in maps[3:5]:
        peaks = find_peaks(z, distance=18, height=0.48, plateau_size=1)[0]
        anchors.append(peaks / FPS)
    seconds = end - start
    global_info = [len(p) / seconds, np.std(p), np.median(b - a), np.quantile(b - a, 0.8)]
    evidence = {}
    vectors = []
    for path in paths:
        times = path.times
        n = len(times) - 1
        if n not in evidence:
            x = np.interp(a, times, np.arange(n + 1))
            y = np.interp(b, times, np.arange(n + 1))
            speed = np.diff(times)
            v = [
                speed.mean(),
                speed.std() / speed.mean(),
                np.abs(np.diff(speed)).mean() / speed.mean(),
            ]
            for steps in (1, 2, 3, 4):
                err = np.abs(steps * x - np.round(steps * x))
                v.extend([err.mean(), np.mean(err < 0.13)])
            for peaks in anchors:
                e = np.interp(peaks, times, np.arange(n + 1))
                v.extend([len(peaks) / n, np.abs(e - np.rint(e)).mean() if len(e) else 0.5])
            evidence[n] = (x, y, v)
        x, y, v = evidence[n]
        bar = path.bar
        q = path.length
        ppq = path.ppq
        unit = seconds / q
        position = x / ppq
        duration = (y - x) / ppq
        row = [
            *global_info,
            *path.meter,
            *v,
            bar,
            ppq,
            unit,
            unit * bar,
            path.bars,
            len(a) / q,
            len(a) / path.bars,
        ]
        row += list(np.quantile(duration, [0.1, 0.25, 0.5, 0.75, 0.9]))
        for steps in (1, 2, 3, 4, 8):
            pos = position * steps
            dist = np.abs(pos - np.rint(pos))
            row.extend(
                [
                    dist.mean(),
                    np.mean(dist < 0.12),
                    np.mean(dist / steps * unit < 0.04),
                    np.mean(duration < 0.65 / steps),
                ]
            )
        for index, ratio in enumerate((1 / bar, 1.0, 2.0, 4.0, ppq)):
            # Score periodic matches of the candidate lattice and nearby half-phases.
            points = np.arange(0, q * ratio, 0.5) / ratio
            sample = maps[
                :, np.rint(path.time(points) * FPS).astype(int).clip(0, maps.shape[1] - 1)
            ]
            avg = sample[:, ::2].mean(axis=1)
            other = sample[:, 1::2].mean(axis=1)
            row.extend(avg)
            row.extend(avg - other)
            row.extend(sample[[0, 3, 4], ::2].std(axis=1))
            if index < 2:
                for peaks in anchors:
                    events = path.position(peaks) * ratio
                    delta = np.abs(events - events.round())
                    row.extend(
                        [
                            len(peaks) / (q * ratio),
                            np.sum(delta < 0.10) / (q * ratio),
                            np.mean(delta < 0.10) if len(delta) else 0,
                        ]
                    )
        vectors.append(row)
    return np.array(vectors)


def features(d):
    data = summary(d)
    options = candidates(data)
    if not options:
        raise ValueError("No viable pulses")
    return options, rhythm_features(data, options)
