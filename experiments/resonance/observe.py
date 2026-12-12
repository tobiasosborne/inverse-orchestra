"""Waveform-only analysis of a proposed polyphonic performance."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix

from experiments.library import Library
from orchestra.parts import NTRAIN, PARTS

RATE, WINDOW, STEP, FFT = 16000, 2048, 320, 4096
FREQ = rfftfreq(FFT, 1 / RATE)
BANDS = np.array([80, 140, 240, 410, 700, 1200, 2050, 3500, 6000])
HARMONICS = np.arange(1, 21)
OFFSETS = np.array([-0.08, 0.025, 0.060, 0.10, 0.155, 0.235, 0.355, 0.515])
BANK = Path("runs/library/bank.npz")
EPS = 1e-8
POWER = 0.62
TILE = 12.0


def unit(x):
    return x / np.maximum(EPS, np.linalg.norm(x, axis=-1, keepdims=True))


@dataclass(frozen=True)
class Calibration:
    cents: float = 0.0
    width_cents: float = 14.0
    balance_db: float = 0.0
    eq_db: tuple[float, ...] = (0.0,) * len(BANDS)

    def __post_init__(self):
        if not (
            abs(self.cents) <= 50
            and 5 <= self.width_cents <= 35
            and abs(self.balance_db) <= 9
            and len(self.eq_db) == len(BANDS)
            and all(abs(v) <= 10 for v in self.eq_db)
        ):
            raise ValueError("Invalid spectral calibration")


@dataclass(frozen=True)
class Evidence:
    notes: np.ndarray
    body: np.ndarray
    section: np.ndarray
    calibration: Calibration


def read_block(file, left, right):
    lo = min(file.frames, max(0, round(left * file.samplerate)))
    hi = min(file.frames, max(0, round(right * file.samplerate)))
    file.seek(lo)
    x = file.read(hi - lo, dtype="float32", always_2d=True)[:, :2]
    if not np.isfinite(x).all() or len(x) == 0:
        raise ValueError("Expected finite audio in the selected interval")
    if file.samplerate != RATE:
        x = soxr.resample(x, file.samplerate, RATE)
    return x


def calibrate(path):
    """Use at most eight seconds, entirely within the first third of the recording."""
    with sf.SoundFile(path) as file:
        seconds = min(8.0, file.frames / file.samplerate / 3)
        if seconds < 0.25:
            return Calibration()
        x = read_block(file, 0, seconds)
    rms = np.sqrt((x * x).mean(axis=0))
    if rms.max() < 1e-7:
        return Calibration()
    balance = 20 * np.log10((rms[-1] + EPS) / (rms[0] + EPS))
    # Circular pitch residuals from local peaks. Broad or multimodal evidence
    # shrinks toward neutral tuning and broadens the partial windows instead.
    windows = np.lib.stride_tricks.sliding_window_view(x, FFT, axis=0)[::1280]
    spec = np.sqrt(np.mean(abs(rfft(windows * np.hanning(FFT), axis=-1)) ** 2, axis=1))
    pick = (spec[:, 1:-1] > spec[:, :-2]) & (spec[:, 1:-1] >= spec[:, 2:])
    pick &= (FREQ[1:-1] > 140) & (FREQ[1:-1] < 2200)
    pick &= spec[:, 1:-1] > 0.06 * spec.max(axis=1, keepdims=True)
    t, k = np.where(pick)
    a, b, c = np.log(spec[t[:, None], k[:, None] + np.arange(3)] + EPS).T
    residual = 0.5 * (c - a) / np.maximum(2 * b - a - c, EPS)
    cents = 1200 * np.log2((k + 1 + residual) * RATE / FFT / 440)
    weight = np.sqrt(spec[t, k + 1])
    center = np.sum(weight * np.exp(2j * np.pi * cents / 100)) / max(EPS, weight.sum())
    tuning = np.angle(center) * 100 / (2 * np.pi) * min(1, abs(center) / 0.28)
    width = np.sqrt(-2 * np.log(np.clip(abs(center), 0.2, 1))) * 100 / (2 * np.pi)
    # Trim the recording's broad colour variation around a declining spectrum.
    levels = []
    for f in BANDS:
        bins = spec[:, (FREQ > f / 1.35) & (FREQ < f * 1.35)]
        levels.append(20 * np.log10(np.quantile(bins, 0.90) + EPS))
    colour = gaussian_filter1d(np.array(levels) + 4.5 * np.log2(BANDS / 700), 0.85)
    eq = np.clip(-0.38 * (colour - np.median(colour)), -5, 5)
    return Calibration(
        float(tuning), float(np.clip(width, 8, 24)), float(np.clip(balance, -5, 5)), tuple(eq)
    )


@lru_cache(maxsize=3)
def _profiles(path, mtime, size):
    source = Library(path)
    shape = np.zeros((128, NTRAIN, 3, 2, len(HARMONICS)), np.float32)
    for k, part in enumerate(PARTS[:NTRAIN]):
        if part.name not in source.instruments:
            continue
        for p in range(part.low, part.high + 1):
            for i, v in enumerate((44, 80, 116)):
                for j, phase in enumerate(("attack", "sustain")):
                    _, e = source.template(part.name, p, v, phase)
                    n = min(len(e), len(HARMONICS))
                    shape[p, k, i, j, :n] = e[:n] ** (POWER / 2)
    shape.flags.writeable = False
    return shape


def profiles(bank):
    path = Path(bank)
    stat = path.stat()
    return _profiles(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def filters(pitches, calibration):
    """A normalized sparse kernel for each pitch and harmonic."""
    f0 = 440 * np.exp2((pitches.astype(float) - 69 + calibration.cents / 100) / 12)
    target = f0[:, None] * HARMONICS
    sigma = np.hypot(0.72 * RATE / WINDOW, target * calibration.width_cents / 1731)
    sigma = np.minimum(sigma, np.maximum(0.23 * f0[:, None], 5.0))
    center = target.ravel()
    spread = sigma.ravel()
    reach = round(2.8 * min(120, spread.max()) * FFT / RATE)
    bins = np.rint(center[:, None] * FFT / RATE).astype(int) + np.arange(-reach, reach + 1)
    row, j = np.nonzero((bins > 0) & (bins < len(FREQ)) & (center[:, None] < 7400))
    col = bins[row, j]
    delta = (FREQ[col] - center[row]) / spread[row]
    keep = abs(delta) < 2.8
    row, col, delta = row[keep], col[keep], delta[keep]
    value = np.exp(-0.5 * delta**2)
    value /= np.sqrt(np.bincount(row, weights=value**2)[row])

    def op(v):
        return csr_matrix((v.astype(np.float32), (row, col)), shape=(len(center), len(FREQ)))

    return target, op(value), op(value * delta), op(value * delta**2)


def decompose(magnitude, kernel, templates, active):
    """Fit one nonnegative gain per active pitch. Return the leave-one-pitch residual."""
    count, h = templates.shape
    groups = csr_matrix(
        (templates.ravel(), np.arange(count * h), np.arange(count + 1) * h),
        shape=(count, count * h),
    )
    dictionary = (groups @ kernel).tocsr()
    gram = (dictionary @ dictionary.T).toarray()
    score = dictionary @ magnitude
    gains = score * active
    for _ in range(7):
        gains *= score / np.maximum(EPS, gram @ gains + 0.015 * score)
    # Add back only the tested pitch, keeping other active pitches subtracted.
    add = (kernel @ dictionary.T).toarray().reshape(count, h, count)
    own = np.einsum("ihi->ih", add)
    residual = magnitude - dictionary.T @ gains
    return residual, own, gains


def part_scores(template, early, sustain, raw):
    """Compare three dynamics with and without competing pitches, including a second voice."""
    attack, body = template[:, :, :, 0], template[:, :, :, 1]

    def match(shapes, vector):
        return np.einsum("nsvh,nh->nsv", shapes, unit(vector))

    first = match(attack, early)
    score = match(body, sustain)
    plain = match(body, raw)
    best = score.max(axis=2)
    ii, jj = np.indices(best.shape)
    chosen = body[ii, jj, score.argmax(axis=2)]
    gram = chosen @ chosen.transpose(0, 2, 1)
    # Residual improvement after fitting another section. Both fitted amplitudes
    # must stay nonnegative. Similar spectra offer little evidence for doubling.
    margin = np.maximum(best[:, :, None] - gram * best[:, None, :], 0)
    extra = margin**2 / (1.04 - gram**2).clip(min=0.04)
    pair = (extra + best[:, None, :] ** 2) * (margin.transpose(0, 2, 1) > 0)
    improvement = np.maximum(0, pair.max(axis=2) - best.max(axis=1, keepdims=True) ** 2)
    leader = best.argmax(axis=1)
    second = extra[ii, jj, leader[:, None]]
    total = best.sum(axis=1, keepdims=True)
    return np.concatenate(
        [
            first,
            score,
            plain,
            np.stack(
                [
                    best,
                    best - plain.max(axis=2),
                    best - first.max(axis=2),
                    best / (total + EPS),
                    best - best.max(axis=1, keepdims=True),
                    improvement,
                    second,
                ],
                axis=2,
            ),
        ],
        axis=2,
    ).astype(np.float32)


def block(x, offset, notes, context, shapes, calibration):
    """Compute one tile of observations. Context carries overlapping pitches only."""
    p, index = np.unique(context[:, 2].astype(int), return_inverse=True)
    h = len(HARMONICS)
    target, kernel, shift, spread = filters(p, calibration)
    valid = target < 7400
    profile = unit(shapes[p] * valid[:, None, None, None, :])
    generic = profile[:, :, :, 1].sum(axis=(1, 2))
    generic += 0.15 * valid / HARMONICS**0.65
    x = x * np.power(10, np.linspace(1, -1, x.shape[1]) * calibration.balance_db / 40).astype(
        np.float32
    )
    x = np.pad(x, ((WINDOW // 2, WINDOW // 2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[::STEP]
    spectrum = rfft(frames * np.hanning(WINDOW).astype(np.float32), n=FFT, axis=-1).transpose(
        1, 2, 0
    )
    eq = np.interp(np.log(FREQ + 1), np.log(BANDS), calibration.eq_db)
    spectrum *= np.power(10, eq[None, :, None] / 20).astype(np.float32)
    l, r = spectrum[0], spectrum[-1]
    power = 0.5 * (abs(l) ** 2 + abs(r) ** 2)
    compressed = power ** (POWER / 2)
    times = offset + np.arange(len(frames)) * STEP / RATE
    active = np.zeros((len(p), len(times)), np.float32)
    for i, (a, b, _) in zip(index, context, strict=True):
        active[i, np.searchsorted(times, a - 0.055) : np.searchsorted(times, b + 0.095)] = 1
    residual, own, gains = decompose(compressed, kernel, unit(generic).astype(np.float32), active)
    query = np.searchsorted(p, notes[:, 2])
    frame = (
        np.rint((notes[:, 0, None] + OFFSETS - offset) * RATE / STEP)
        .astype(int)
        .clip(0, len(times) - 1)
    )

    def sample(data, op=kernel):
        grid = (op @ data).reshape(len(p), h, len(times)).transpose(0, 2, 1)
        return grid[query[:, None], frame]

    raw = sample(compressed)
    cleaned = sample(residual) + own[query, None, :] * gains[query[:, None], frame, None]
    isolated = np.maximum(cleaned, 0.10 * raw)
    # Ignore post-release frames when pooling. A short note still gets one
    # body frame, whose analysis window can overlap the following attack.
    hold = notes[:, 1] - notes[:, 0]
    keep = (OFFSETS[None, :] <= np.maximum(hold, 0.07)[:, None]) & (OFFSETS[None, :] >= 0.05)
    mask = keep[:, :, None].astype(np.float32)
    count = mask.sum(axis=1)
    body = (mask * isolated).sum(axis=1) / count
    shared = (mask * raw).sum(axis=1) / count
    attack = isolated[:, 1:3].mean(axis=1)
    before = raw[:, 0]
    presence = np.maximum(body - 0.52 * before, 0)
    section = part_scores(profile[query], attack, presence, shared)
    # Peak width, pitch drift, stereo balance and phase consistency per partial.
    energy = sample(power) + EPS
    centroid = sample(power, shift) / energy
    variance = sample(power, spread) / energy - centroid**2
    phase = sample(r * l.conj()) / energy
    pan = sample(0.5 * (abs(r) ** 2 - abs(l) ** 2)) / energy
    previous = np.roll(spectrum, 1, axis=2)
    previous[:, :, 0] = 0
    cross = sample((spectrum * previous.conj()).mean(axis=0))
    advance = np.exp(-2j * np.pi * target[query, None, :] * STEP / RATE)
    coherent = cross * advance / np.sqrt(energy * (sample(np.roll(power, 1, axis=1)) + EPS))

    def pool(v):
        return (v * mask).sum(axis=1) / count

    mass = unit(body) ** 2

    def average(v):
        return np.sum(mass * v, axis=1)

    motion = pool(abs(centroid - pool(centroid)[:, None, :]))
    group = [
        pool(variance),
        motion,
        pool(pan),
        pool(phase.real),
        pool(phase.imag),
        abs(pool(phase)),
        abs(pool(coherent)),
        pool(abs(coherent)),
        pool(centroid),
    ]
    moments = [average(z) for z in group]
    moments += [average((z - u[:, None]) ** 2) for z, u in zip(group, moments, strict=True)]

    def strength(v):
        return np.linalg.norm(v, axis=-1)

    activity = unit(body)
    stats = np.column_stack(
        [
            np.log(hold + 0.01),
            strength(body) / (strength(shared) + EPS),
            strength(attack) / (strength(attack) + strength(before) + EPS),
            np.sum(unit(shared) * activity, axis=1),
            np.sum(unit(attack) * activity, axis=1),
            np.sum(unit(before) * activity, axis=1),
            *moments,
            np.sum(mass * HARMONICS, axis=1),
            np.sum(mass[:, ::2], axis=1),
            np.sum(mass**2, axis=1),
            np.sum(mass * (pool(abs(coherent)) - abs(pool(coherent))), axis=1),
        ]
    )
    features = np.column_stack([stats, unit(shared), activity, unit(attack), unit(presence)])
    return features.astype(np.float32), section


def describe(path, notes, *, bank=BANK, calibration=None):
    """Measure rows [start seconds, end seconds, concert MIDI] in original row order.

    Each row can support several sections on the same pitch. Spectrum memory
    is bounded by the current tile and its margins. The output grows with rows.
    """
    notes = np.array(notes, dtype=float, copy=True)
    if notes.ndim != 2 or notes.shape[1] != 3 or not np.isfinite(notes).all():
        raise ValueError("Expected finite Nx3 notes")
    if (
        np.any(notes[:, 0] < 0)
        or np.any(notes[:, 1] <= notes[:, 0])
        or np.any((notes[:, 2] < 0) | (notes[:, 2] > 127))
    ):
        raise ValueError("Invalid onset, release or pitch")
    notes[:, 2] = np.rint(notes[:, 2])
    if calibration is None:
        calibration = calibrate(path)
    body = np.empty((len(notes), 108), np.float32)
    section = np.empty((len(notes), NTRAIN, 16), np.float32)
    if not len(notes):
        return Evidence(notes, body, section, calibration)
    shapes = profiles(bank)
    with sf.SoundFile(path) as file:
        duration = file.frames / file.samplerate
        if notes[:, 0].max() >= duration:
            raise ValueError("Attack starts after end of recording")
        buckets = np.floor(notes[:, 0] / TILE).astype(int)
        for t in np.unique(buckets):
            left = max(0.0, t * TILE - 0.40)
            right = min(duration, (t + 1) * TILE + 0.85)
            context = notes[(notes[:, 0] < right + 0.1) & (notes[:, 1] > left - 0.12)]
            x = read_block(file, left, right)
            rows = np.flatnonzero(buckets == t)
            for i in range(0, len(rows), 512):
                idx = rows[i : i + 512]
                body[idx], section[idx] = block(x, left, notes[idx], context, shapes, calibration)
    if not np.isfinite(body).all() or not np.isfinite(section).all():
        raise ValueError("Nonfinite observations")
    return Evidence(notes, body, section, calibration)
