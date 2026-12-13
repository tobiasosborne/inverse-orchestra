"""Predict a withheld block with compact local harmonic models.

Pass the two fit blocks alone to fit(). Only Forecast.evaluate() receives
the third block. The independent magnitude path uses no inter-block phase.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import fft, rfft
from scipy.signal.windows import hann

METRICS = ("signed", "complex", "magnitude", "blind", "scrambled")
VERSION = "inverse-orchestra/phase-fit-1"


@dataclass(frozen=True)
class Plan:
    """Durations in milliseconds. Use forward=True for two past windows."""

    rate: int = 48000
    flank: int = 40
    gap: int = 4
    hold: int = 24
    forward: bool = False
    drift: bool = True
    partials: int = 8

    def __post_init__(self):
        if (
            self.rate < 8000
            or self.rate % 2000
            or min(self.flank, self.hold) < 8
            or self.gap < 0
            or not 1 <= self.partials <= 14
        ):
            raise ValueError("Invalid block geometry or partial count")

    @property
    def slices(self):
        scale = self.rate // 1000
        flank, gap, hold = (x * scale for x in (self.flank, self.gap, self.hold))
        first = slice(0, flank)
        if self.forward:
            second = slice(flank + gap, 2 * flank + gap)
            target = slice(second.stop + gap, second.stop + gap + hold)
        else:
            target = slice(flank + gap, flank + gap + hold)
            second = slice(target.stop + gap, target.stop + gap + flank)
        return first, second, target

    @property
    def size(self):
        return max(s.stop for s in self.slices)

    def split(self, x):
        """Copies ensure that fit blocks share no backing memory with the target."""
        if np.shape(x) != (self.size,):
            raise ValueError("Wrong block size")
        return tuple(np.array(x[s], dtype=float, copy=True) for s in self.slices)


@dataclass(frozen=True)
class Source:
    pitch: int
    cents: float = 0.0
    profile: tuple = ()

    @classmethod
    def from_note(cls, n, players):
        voice = players[n.chair]
        return cls(n.pitch, voice.cents, tuple(voice.harmonics(n.pitch)))


@dataclass(frozen=True)
class Components:
    """One row per hypothesized source. Frequency and drift are Hz and Hz/s."""

    frequency: np.ndarray
    slope: np.ndarray
    coefficients: np.ndarray

    def analytic(self, times):
        """Each harmonic has its own complex coefficient at the common origin."""
        cycles = self.frequency[:, None] * times + 0.5 * self.slope[:, None] * times**2
        unit = np.exp(2j * np.pi * cycles)
        shape = (*self.coefficients.shape, len(times))
        powers = np.cumprod(np.broadcast_to(unit[:, None], shape), axis=1)
        return powers * self.coefficients[:, :, None]


@dataclass(frozen=True)
class Loss:
    """Dimensionless ratios to target energy. Row zero is always the omission."""

    ratios: np.ndarray
    energies: np.ndarray

    @property
    def gains(self):
        return self.ratios[:1] - self.ratios[1:]

    def gain(self, metric):
        return self.gains[:, METRICS.index(metric)]

    @classmethod
    def combine(cls, scores):
        """Pool numerator and denominator separately over disjoint blocks."""
        scores = tuple(scores)
        if not scores:
            raise ValueError("No blocks to score")
        energies = sum(s.energies for s in scores)
        return cls(sum(s.ratios * s.energies for s in scores) / energies, energies)


def _alternatives(rows, n):
    """Render a common background plus zero or one candidate at a time."""
    base = rows[:n].sum(axis=0, keepdims=True)
    return np.concatenate([base, base + rows[n:]])


def _energy(a):
    return np.sum(np.abs(a) ** 2, axis=-1)


@dataclass(frozen=True)
class Forecast:
    """Stores fitted sinusoids only. No raw samples, residuals or answer keys."""

    plan: Plan
    neighbors: int
    coherent: Components
    independent: Components

    def waveforms(self):
        t = _geometry(self.plan).test
        notes = self.coherent.analytic(t).real.sum(axis=1)
        return _alternatives(notes, self.neighbors)

    def evaluate(self, held):
        g = _geometry(self.plan)
        x = _finite(held, len(g.test))
        y = self.waveforms()
        wave = _energy(x - y)
        # Exact Parseval weighting, including both sides of the complex FFT.
        reference = fft(x * g.taper, norm="ortho", workers=1)
        z = fft(y * g.taper, axis=-1, norm="ortho", workers=1)
        complex_loss = _energy(reference - z)
        magnitude = _energy(abs(reference) - abs(z))

        # Expected power of Re(z) under independent uniform phases is
        # (|Z[f]|^2 + |Z[-f]|^2)/4. No fitted phases enter this control.
        tones = self.independent.analytic(g.test)
        spectra = fft(tones * g.taper, axis=-1, norm="ortho", workers=1)
        power = np.sum(np.abs(spectra) ** 2, axis=1)
        power = 0.25 * (power + np.roll(power[:, ::-1], 1, axis=1))
        expected = np.sqrt(_alternatives(power, self.neighbors))
        blind = _energy(abs(reference) - expected)

        # Expected signed loss after randomizing each candidate phase while
        # keeping the same background, tuning and individual partial levels.
        extra = 0.5 * len(x) * _energy(self.coherent.coefficients[self.neighbors :])
        scrambled = wave[0] + np.r_[0.0, extra]
        losses = np.column_stack((wave, complex_loss, magnitude, blind, scrambled))
        a, b = max(1e-20, _energy(x)), max(1e-20, _energy(reference))
        energies = np.array([a, b, b, b, a])
        return Loss(losses / energies, energies)


@dataclass(frozen=True)
class _Geometry:
    length: int
    nfft: int
    bin_hz: float
    centers: np.ndarray
    train: np.ndarray
    phase: np.ndarray
    test: np.ndarray
    taper: np.ndarray
    offsets: np.ndarray
    drifts: np.ndarray
    prior: np.ndarray


@lru_cache(maxsize=24)
def _geometry(plan):
    left, right, test = plan.slices
    n = left.stop
    nfft = 1 << (8 * n - 1).bit_length()
    bin_hz = plan.rate / nfft
    centers = np.array([n / 2, right.start + n / 2])
    origin = centers.mean()
    train = hann(n, sym=False)
    train *= 2 / train.sum()
    phase = np.exp(1j * np.pi * n * np.arange(nfft // 2 + 1) / nfft)
    times = (np.arange(test.start, test.stop) - origin) / plan.rate
    offsets, drifts = (
        u.ravel()
        for u in np.meshgrid(np.arange(-48, 49, 6), [-32, -16, 0, 16, 32] if plan.drift else [0])
    )
    prior = np.exp(-0.02 * (offsets / 48) ** 2 - 0.025 * (drifts / 32) ** 2)
    return _Geometry(
        n,
        nfft,
        bin_hz,
        (centers - origin) / plan.rate,
        train,
        phase,
        times,
        hann(len(times), sym=False),
        offsets,
        drifts,
        prior,
    )


def _finite(x, n):
    x = np.asarray(x, dtype=float)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples of the designated length")
    return x


def _hz(note):
    if not 0 <= note.pitch <= 127 or not abs(note.cents) <= 100:
        raise ValueError("Invalid pitch or tuning")
    return 440 * np.exp2((note.pitch - 69 + note.cents / 100) / 12)


def _shrink(note, k):
    amplitude = np.asarray(note.profile or tuple(1 / np.arange(1, k + 1)), float)[:k]
    if amplitude.shape != (k,) or not np.isfinite(amplitude).all() or np.min(amplitude) < 0:
        raise ValueError("Invalid partial amplitudes")
    power = amplitude**2 / max(1e-12, amplitude @ amplitude)
    return (power + 0.006) / (power + 0.018)


def _interpolate(x, position):
    m = position.astype(np.int32)
    return x[m] + (x[m + 1] - x[m]) * (position - m)


def _search(g, notes, k, spectrum, magnitude):
    """Same frequency hypotheses, taper, shrinkage and grid prior in both fits.

    Approximate the chirp within a short flank by its tangent. Rotate its
    complex projection back to time zero. The magnitude fit interpolates
    magnitudes before any cross-block averaging and cannot use phase.
    """
    base = np.array([_hz(n) for n in notes])
    f = base[:, None] * np.exp2(g.offsets / 1200)
    slope = f * (np.exp2(g.drifts / 1200) - 1) / 0.072
    h = np.arange(1, k + 1)
    z = np.zeros((*f.shape, k), complex)
    a = np.zeros(z.shape, float)
    for t, spec, mag in zip(g.centers, spectrum, magnitude, strict=True):
        location = (f + t * slope)[:, :, None] * h / g.bin_hz
        if location.max() >= len(spec) - 1:
            raise ValueError("Harmonic crosses the Nyquist boundary")
        phase = np.exp(-2j * np.pi * ((f * t + 0.5 * slope * t**2)[:, :, None] * h))
        z += 0.5 * _interpolate(spec, location) * phase
        a += 0.5 * _interpolate(mag, location)
    shrink = np.stack([_shrink(n, k) for n in notes])[:, None, :]

    def choose(values):
        level = np.sum(shrink * abs(values) ** 2, axis=2)
        ix = (np.arange(len(notes)), np.argmax(level * g.prior, axis=1))
        return Components(f[ix], slope[ix], (shrink * values)[ix])

    return choose(z), choose(a)


def _subtract(g, spectra, fit, *, power):
    """Subtract a nuisance tone from the next search on the fit blocks only.

    Use the Hann main lobe and four sidelobes around each partial. For the
    phase-blind fit remove predicted power, clipping at zero.
    """
    h = np.arange(1, fit.coefficients.shape[1] + 1)
    grid = np.arange(-5 * g.nfft // g.length, 5 * g.nfft // g.length + 2)
    for frame, t in zip(spectra, g.centers, strict=True):
        center = (fit.frequency[0] + t * fit.slope[0]) * h / g.bin_hz
        ix = np.rint(center).astype(int)[:, None] + grid
        valid = (ix >= 0) & (ix < len(frame))
        u = (ix - center[:, None]) * (g.length / g.nfft)
        # Continuous Hann kernel on a fine grid, normalized to unity at its centre.
        window = np.sinc(u) + 0.5 * (np.sinc(u - 1) + np.sinc(u + 1))
        response = fit.coefficients[0, :, None] * window
        if power:
            values = frame**2
            np.add.at(values, ix[valid], -(response[valid] ** 2))
            frame[:] = np.sqrt(values.clip(min=0))
        else:
            angle = 2 * np.pi * (fit.frequency[0] * t + 0.5 * fit.slope[0] * t**2)
            predicted = response * np.exp(1j * angle * h)[:, None]
            np.add.at(frame, ix[valid], -predicted[valid])


def _stack(parts):
    def flatten(name):
        return np.concatenate([getattr(p, name) for p in parts])

    return Components(flatten("frequency"), flatten("slope"), flatten("coefficients"))


def fit(left, right, candidates, background=(), *, plan=Plan()):
    """Fit equal-size, independent hypotheses on the two designated flanks.

    The caller supplies Source objects in a fixed order for background
    voices. Candidates compete separately against the identical remainder.
    """
    candidates, background = tuple(candidates), tuple(background)
    if not candidates:
        raise ValueError("No candidates")
    g = _geometry(plan)
    x = np.stack([_finite(w, g.length) for w in (left, right)])
    spec = rfft(x * g.train, n=g.nfft, axis=-1, workers=1) * g.phase
    mag = abs(spec)
    limit = max(_hz(s) for s in (*candidates, *background))
    count = min(plan.partials, int(0.45 * plan.rate / limit))
    if count < 1:
        raise ValueError("Pitch above usable range")
    signed, blind = [], []
    for n in background:
        a, b = _search(g, [n], count, spec, mag)
        _subtract(g, spec, a, power=False)
        _subtract(g, mag, b, power=True)
        signed.append(a)
        blind.append(b)
    a, b = _search(g, candidates, count, spec, mag)
    return Forecast(plan, len(background), _stack([*signed, a]), _stack([*blind, b]))
