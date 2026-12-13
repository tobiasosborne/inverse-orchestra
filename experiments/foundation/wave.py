"""Low-string combs. The upper octave occupies only even teeth of the lower one."""

from functools import lru_cache

import numpy as np
import soundfile as sf
import soxr
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d
from scipy.sparse import csr_matrix

from orchestra.parts import PERC

from .candidates import MAX, MIN

RATE = 8000
HOP = 120
FFT = 4096
PARTIALS = np.arange(1, 15)
PITCHES = np.arange(MIN - 2, MAX + 3)
EPS = 1e-8
TILE = 12
OFFSETS = np.array([-0.13, -0.09, -0.045, 0.025, 0.06, 0.10, 0.14, 0.18, 0.23, 0.30])


@lru_cache(maxsize=3)
def combs(length):
    f0 = 440 * np.exp2((PITCHES - 69) / 12)
    target = f0[:, None] * PARTIALS
    bandwidth = np.minimum(np.hypot(0.65 * RATE / length, target * 0.010), 0.18 * f0[:, None])
    center = target.ravel() * FFT / RATE
    sigma = bandwidth.ravel() * FFT / RATE
    dx = np.arange(-int(6 * sigma.max() + 2), int(6 * sigma.max() + 3))
    bins = np.rint(center[:, None]).astype(int) + dx
    offset = (bins - center[:, None]) / sigma[:, None]
    allowed = (bins > 0) & (bins < FFT // 2) & (target.ravel()[:, None] < 0.47 * RATE)

    def build(delta):
        row, j = np.nonzero(allowed & (abs(delta) < 2.8))
        weight = np.exp(-0.5 * delta[row, j] ** 2)
        weight /= np.bincount(row, weights=weight)[row]
        return csr_matrix(
            (weight.astype(np.float32), (row, bins[row, j])), shape=(len(center), 1 + FFT // 2)
        )

    return build(offset), build(abs(offset) - 2.5)


def isolation(query, context, length):
    """Estimate the fraction of each partial free of simultaneous competitors.

    Weight frequency collisions by temporal overlap. A player on the same
    fundamental cannot explain away the pitch under test.
    """
    f0 = 440 * np.exp2((query[:, 2] - 69) / 12)
    root = 440 * np.exp2((context[:, 2] - 69) / 12)
    weights = np.ones((len(query), len(PARTIALS)))
    for i, (a, b, p) in enumerate(query):
        b = a + min(0.19, max(0.11, b - a))
        overlap = np.maximum(
            0,
            (np.minimum(context[:, 1] + 0.045, b) - np.maximum(context[:, 0] - 0.04, a)) / (b - a),
        )
        other = (overlap > 0) & (context[:, 2] != p)
        if not other.any():
            continue
        centers = f0[i] * PARTIALS
        g = root[other, None]
        distance = centers - np.maximum(1, np.rint(centers / g)) * g
        width = np.hypot(0.87 * RATE / length, 0.016 * centers)
        collision = overlap[other, None] * np.exp(-0.5 * (distance / width) ** 2)
        weights[i] = 1 - 0.95 * collision.max(axis=0)
    return weights


def extract(x, m, context, offset, length):
    """Attack, sustain, phase advance and peak prominence for each harmonic."""
    kernel, sides = combs(length)
    pad = np.pad(x, ((length // 2, length // 2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(pad, length, axis=0)[::HOP]
    spectrum = rfft(frames * np.hanning(length).astype(np.float32), n=FFT, axis=2, workers=1)
    left, right = spectrum[:, 0], spectrum[:, -1]
    power = 0.5 * (abs(left) ** 2 + abs(right) ** 2)
    overall = np.sqrt(power.sum(axis=1) * length / FFT)
    ref = np.maximum(overall, 0.22 * maximum_filter1d(overall, size=81)) + EPS
    shape = (len(PITCHES), len(PARTIALS), len(frames))
    center = (kernel @ np.ascontiguousarray(power.T)).reshape(shape)
    adjacent = (sides @ np.ascontiguousarray(power.T)).reshape(shape)
    position = (m[:, 0, None] + OFFSETS - offset) * RATE / HOP
    t = np.rint(position).astype(int).clip(0, len(frames) - 1)
    p = m[:, 2].astype(int) - PITCHES[0]

    def pick(y):
        return y[p[:, None], :, t]

    amplitude = np.sqrt(pick(center))
    flanks = np.sqrt(pick(adjacent))
    width = ref[t]
    z = np.log1p(100 * amplitude / width[:, :, None])
    excess = z - np.log1p(100 * flanks / width[:, :, None])
    confidence = np.exp(-np.maximum(0, -excess) * 2.5)
    clarity = (z + 0.7 * excess) * confidence
    # Compare onset gain to both neighboring semitone hypotheses. Raw
    # fundamentals can be below the mainlobe resolution.
    rivals = np.maximum(
        np.sqrt(center[(p - 1)[:, None], :, t]), np.sqrt(center[(p + 1)[:, None], :, t])
    )
    contrast = z - np.log1p(100 * rivals / width[:, :, None])
    phase = np.exp(
        -2j
        * np.pi
        * 440
        * np.exp2((m[:, 2] - 69) / 12)[:, None, None]
        * PARTIALS[None, None, :]
        * (HOP / RATE)
    )
    advance = (
        left * np.roll(left.conj(), 1, axis=0) + right * np.roll(right.conj(), 1, axis=0)
    ) * 0.5
    advance[0] = 0
    scale = (kernel @ np.ascontiguousarray(advance.T)).reshape(shape)
    denom = np.sqrt(center * np.roll(center, 1, axis=2))
    consistency = (pick(scale) * phase).real / (EPS + pick(denom))
    free = isolation(m, context, length)
    prior = np.sqrt(PARTIALS)
    features = []
    energy = amplitude[:, 3:6].mean(1)
    past = amplitude[:, :3].mean(1)
    body = z[:, 3:6].mean(1)
    regular = excess[:, 3:6].mean(1)
    new = np.log1p(energy / (EPS + past + 0.008 * width[:, 3:6].mean(1)[:, None]))
    # A missing fundamental leaves the higher odd harmonics available.
    for h in [PARTIALS % 2 == 1, (PARTIALS % 2 == 1) & (PARTIALS >= 3), PARTIALS % 2 == 0]:
        w = free * h / prior

        def pooled(v, w=w):
            return np.sum(w * v, axis=1) / (0.1 + w.sum(axis=1))

        short = clarity[:, 3:6].mean(1)
        features.extend(
            [
                w.sum(axis=1),
                pooled(body),
                pooled(short),
                pooled(regular),
                pooled(contrast[:, 3:6].mean(1)),
                pooled(energy / (EPS + width[:, 3:6].mean(1)[:, None])),
                pooled(new),
                pooled(new * regular),
                pooled(short - clarity[:, :3].mean(1)),
                pooled(short - clarity[:, 6:9].mean(1)),
                pooled(clarity[:, 7:10].mean(1)),
                pooled(consistency[:, 3:6].mean(1)),
                pooled((regular > 0.3) * new),
                pooled((regular > 0.3) * body),
                pooled(z[:, 3:6].max(1) - z[:, :3].max(1)),
            ]
        )
    features.extend([*new[:, :6].T, *regular[:, :6].T, *free[:, :6].T])
    return np.column_stack(features).astype(np.float32)


def measure(path, meta, attacks):
    """Compute two sets of comb measurements with bounded spectrum memory."""
    rows = np.empty((len(meta), 126), np.float32)
    context = np.array([(e.start, e.end, e.pitch) for e in attacks if e.part != PERC]).reshape(
        -1, 3
    )
    with sf.SoundFile(path) as file:
        rate = file.samplerate
        if np.any(meta[:, 0] >= file.frames / rate):
            raise ValueError("Attack starts after end of recording")
        bins = np.floor(meta[:, 0] / TILE).astype(int)
        for k in np.unique(bins):
            origin = max(k * TILE - 1, 0)
            end = min(file.frames, ((k + 1) * TILE + 2) * rate)
            file.seek(origin * rate)
            x = file.read(int(end - origin * rate), always_2d=True, dtype="float32")[:, :2]
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite input")
            if rate != RATE:
                x = soxr.resample(x, rate, RATE)
            idx = np.flatnonzero(bins == k)
            active = context[(context[:, 0] < end / rate) & (context[:, 1] > origin)]
            rows[idx, :63] = extract(x, meta[idx], active, origin, 800)
            rows[idx, 63:] = extract(x, meta[idx], active, origin, 1910)
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite harmonic measurements")
    return rows
