"""Small harmonic players estimated from an earlier passage of one mixture."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann

from symphony.score import Chair

RATE = 16000
PARTIALS = np.arange(1, 15)
REGISTERS = np.arange(32, 99, 6)
MAX_FREQ = 6750
TUNING = np.arange(-42, 43, 3)


def hz(pitch, cents=0):
    return 440 * np.exp2((np.asarray(pitch) - 69 + np.asarray(cents) / 100) / 12)


def mono(x):
    y = np.asarray(x, dtype=np.float32)
    if y.ndim != 1 or len(y) < 1000 or not np.isfinite(y).all():
        raise ValueError("Expected finite mono samples at 16 kHz")
    return y


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def generic():
    return _unit(PARTIALS**-1.10)


@dataclass(frozen=True)
class Voice:
    chair: Chair
    cents: float
    shape: np.ndarray
    examples: int

    def harmonics(self, pitch):
        x = np.clip((pitch - REGISTERS[0]) / 6, 0, len(REGISTERS) - 1)
        lo = min(int(x), len(REGISTERS) - 2)
        w = x - lo
        raw = (1 - w) * self.shape[lo] + w * self.shape[lo + 1]
        return _unit(raw * (hz(pitch) * PARTIALS < MAX_FREQ))

    def as_dict(self):
        return {
            "chair": self.chair.code,
            "tuning_cents": self.cents,
            "shape": self.shape.tolist(),
            "examples": self.examples,
        }


@dataclass(frozen=True)
class Players:
    voices: tuple[Voice, ...]
    end: float

    def __getitem__(self, chair):
        return next(v for v in self.voices if v.chair == chair)

    def generic(self):
        base = np.tile(generic(), (len(REGISTERS), 1))
        return Players(tuple(Voice(v.chair, v.cents, base, 0) for v in self.voices), self.end)

    def permuted(self):
        shifted = self.voices[1:] + self.voices[:1]
        return Players(
            tuple(
                Voice(v.chair, w.cents, w.shape, w.examples)
                for v, w in zip(self.voices, shifted, strict=True)
            ),
            self.end,
        )

    def as_dict(self):
        return {
            "version": "inverse-orchestra/revision-1",
            "fit_end_seconds": float(self.end),
            "registers": REGISTERS.tolist(),
            "voices": [v.as_dict() for v in self.voices],
        }


def _partial_spectrum(y, center, pitch, other):
    """Mask harmonics shared with already sounding neighbours in the mixture."""
    n = 2048
    a = round(center * RATE) - n // 2
    if a < 0 or a + n > len(y):
        return
    frequencies = hz(pitch, TUNING[:, None]) * PARTIALS
    band = frequencies[len(TUNING) // 2]
    valid = band < MAX_FREQ
    if len(other):
        interferers = hz(other)[:, None] * PARTIALS
        gap = abs(band[:, None] - interferers.ravel())
        valid &= gap.min(axis=1) > np.maximum(17, 0.032 * band)
    if valid.sum() < 2:
        return
    z = np.abs(rfft(y[a : a + n] * hann(n, sym=False).astype(np.float32), 8192, workers=1))
    spectra = np.interp(frequencies * 8192 / RATE, np.arange(len(z)), z, right=0) * valid
    # Prefer plausible common tuning in the presence of vibrato or leakage.
    level = np.sqrt(np.sum(spectra**2 / np.sqrt(PARTIALS), axis=1))
    j = np.argmax(level * (1 - 0.1 * (TUNING / 42) ** 2))
    peak = spectra[j]
    if np.max(peak) < 1e-6:
        return
    # A narrow harmonic can land a few cents away from the joint maximum.
    return TUNING[j], valid, np.max(spectra[max(0, j - 2) : j + 3], axis=0)


def fit_players(y, attacks, end_s, *, chairs=None):
    """Read only the prefix. The remaining notes declare the available chairs."""
    y = mono(y)[: round(end_s * RATE)]
    if not len(y) or end_s <= 0:
        raise ValueError("The opening passage is empty")
    cohort = tuple(sorted({a.chair for a in attacks} if chairs is None else set(chairs)))
    if not cohort:
        raise ValueError("No players")
    prefix = [a for a in attacks if a.start < end_s]
    times = np.array([a.start for a in prefix])
    ends = np.array([a.end for a in prefix])
    pitch = np.array([a.pitch for a in prefix])
    records = []
    for j, note in enumerate(prefix):
        if note.end > end_s or note.end - note.start < 0.125 or note.confidence < 0.55:
            continue
        center = note.start + min(0.18, 0.52 * (note.end - note.start))
        mask = (times < center + 0.045) & (ends > center - 0.045)
        mask[j] = False
        entry = _partial_spectrum(y, center, note.pitch, pitch[mask])
        if entry is not None:
            cents, visible, raw = entry
            records.append((note, cents, visible, raw))
    common = float(np.median([v[1] for v in records])) if records else 0.0
    models = []
    for chair in cohort:
        seen = [r for r in records if r[0].chair == chair]
        n = len(seen)
        prior = generic()
        shape = np.tile(prior, (len(REGISTERS), 1))
        cents = common
        if n:
            cents = (n * float(np.median([v[1] for v in seen])) + 4 * common) / (n + 4)
            mid = np.array([v[0].pitch for v in seen])
            wt = np.array([v[0].confidence * (0.5 + 0.5 * v[0].affinity) for v in seen])
            close = np.exp(-0.5 * ((REGISTERS[:, None] - mid) / 7) ** 2) * wt
            visible = np.stack([r[2] for r in seen])
            amplitude = np.stack([r[3] for r in seen])
            # Estimate the hidden components using the fitted shape in
            # two passes. Only observed components update the next fit.
            for _ in range(2):
                anchor = shape[np.argmin(abs(mid[:, None] - REGISTERS), axis=1)]
                weight = _unit(amplitude) * np.linalg.norm(anchor * visible, axis=1, keepdims=True)
                estimates = (close @ weight + 1.6 * prior) / (close @ visible + 1.6)
                shape = _unit(estimates)
        models.append(Voice(chair, float(cents), shape, n))
    return Players(tuple(models), float(end_s))
