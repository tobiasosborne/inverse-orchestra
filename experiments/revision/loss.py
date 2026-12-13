"""Coordinate updates of a signed additive waveform and phase-marginal STFT power."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann

from .tone import RATE, hz, mono

SIZES = (512, 2048)
GAINS = np.array([0.075, 0.14, 0.23, 0.36, 0.51, 0.7, 0.91, 1.18, 1.52], dtype=np.float32)


@dataclass(frozen=True)
class Settings:
    signed_weight: float = 0.08
    fitted_phase: bool = True
    detune: tuple = (-18, 0, 18)

    def __post_init__(self):
        if not 0 <= self.signed_weight <= 1 or not self.detune or max(map(abs, self.detune)) > 50:
            raise ValueError("Invalid synthesis search")


DEFAULT = Settings()


@dataclass
class Spectrum:
    n: int
    window: np.ndarray
    target: np.ndarray
    power: np.ndarray

    @classmethod
    def build(cls, x, n):
        hop = n // 2
        win = hann(n, sym=False).astype(np.float32)
        # Normalize the one-sided FFT to approximately the sample energy.
        win *= np.sqrt(2 * hop / (n * np.sum(win**2)))
        signals = np.lib.stride_tricks.sliding_window_view(np.pad(x, hop), n)[::hop]
        amplitude = np.abs(rfft(signals * win, axis=-1, workers=1)).ravel()
        return cls(n, win, amplitude, np.zeros_like(amplitude))

    def patch(self, start, z):
        """Expected power under a uniform phase from two quadrature renders."""
        hop = self.n // 2
        first, offset = divmod(start, hop)
        fragments = np.empty((2, len(z)), np.float32)
        fragments[0] = z.real
        fragments[1] = z.imag
        prepared = np.pad(fragments, ((0, 0), (offset + hop, self.n)))
        rows = np.lib.stride_tricks.sliding_window_view(prepared, self.n, axis=1)[:, ::hop]
        spectra = rfft(rows * self.window, axis=-1, workers=1)
        averaged = 0.5 * np.sum(abs(spectra) ** 2, axis=0).ravel()
        index = np.flatnonzero(averaged > 1e-6 * averaged.max())
        shift = first * (hop + 1)
        index = index[index + shift < len(self.power)]
        return index + shift, averaged[index]

    def change(self, patch, square):
        ix, z = patch
        before = self.power[ix]
        before_magnitude = np.sqrt(before)
        after = np.sqrt(before[None, :] + square[:, None] * z)
        # Expansion of ||A - sqrt(P + g^2 Z)||^2 - ||A - sqrt(P)||^2.
        return square * np.sum(z) - 2 * ((after - before_magnitude) @ self.target[ix])

    def add(self, patch, square):
        ix, z = patch
        self.power[ix] = np.maximum(0, self.power[ix] + np.float32(square) * z)


@dataclass
class Render:
    start: int
    waveform: np.ndarray
    patches: tuple
    gain: float
    phase: float
    cents: float

    def add(self, scene, sign):
        sl = slice(self.start, self.start + len(self.waveform))
        scene.rendered[sl] += np.float32(sign * self.gain) * self.waveform
        for view, patch in zip(scene.spectra, self.patches, strict=True):
            view.add(patch, sign * self.gain**2)


@dataclass
class Choice:
    rendered: Render
    cost: float
    wave: float
    spectral: float
    gain: float
    support: float

    def record(self):
        return {
            "cost": self.cost,
            "wave": self.wave,
            "power": self.spectral,
            "relative_gain": self.gain,
            "support": self.support,
            "cents": self.rendered.cents,
            "phase": self.rendered.phase,
        }


def oscillator(note, voice, cents, frames):
    """A fixed harmonic shape, one frequency, no source samples or note residuals."""
    start = round(note.start * RATE)
    duration = note.end - note.start
    stop = min(round((note.end + 0.055) * RATE), frames)
    if start < 0 or stop <= start:
        raise ValueError("Attack outside recording")
    t = np.arange(stop - start, dtype=float) / RATE
    attack = min(0.032, 0.22 * duration)
    rise = np.sin(np.minimum(1, t / attack) * (np.pi / 2)) ** 2
    ending = np.exp(-np.maximum(t - duration, 0) / 0.019)
    env = (np.sqrt(2) * rise * ending).astype(np.float32)
    f0 = hz(note.pitch, cents)
    coefficients = voice.harmonics(note.pitch)
    # A stable phase pattern keeps both candidates independent of the
    # recording. The fitted scalar below rotates all partials together.
    pattern = np.exp(1j * 1.77 * np.arange(len(coefficients)) ** 2)
    unit = np.exp(2j * np.pi * f0 * t).astype(np.complex64)
    wave = unit * np.polynomial.polynomial.polyval(
        unit, (coefficients * pattern).astype(np.complex64)
    )
    return start, env * wave


class Scene:
    """One local synthesis hypothesis. Each change updates only its support."""

    def __init__(self, x, settings=DEFAULT):
        self.target = mono(x)
        self.rendered = np.zeros_like(self.target)
        self.spectra = [Spectrum.build(self.target, n) for n in SIZES]
        self.settings = settings

    def total(self):
        return float(np.sum((self.target - self.rendered) ** 2, dtype=float)), tuple(
            float(np.sum((s.target - np.sqrt(s.power)) ** 2, dtype=float)) for s in self.spectra
        )

    def offer(self, note, voice):
        best = None
        for offset in self.settings.detune:
            cents = voice.cents + offset
            start, z = oscillator(note, voice, cents, len(self.target))
            sl = slice(start, start + len(z))
            target = self.target[sl]
            residual = target - self.rendered[sl]
            energy = float(np.dot(target, target))
            scale = max(1e-12, energy)
            rms = np.sqrt(max(1.0e-14, energy / len(z)))
            gains = GAINS * np.float32(rms)
            squares = gains**2
            # One phase parameter. An independent check can fix it to zero.
            phase = float(np.angle(np.dot(residual, z))) if self.settings.fitted_phase else 0.0
            unit = z.real * np.float32(np.cos(phase)) + z.imag * np.float32(np.sin(phase))
            wave = squares * np.dot(unit, unit) - 2 * gains * np.dot(unit, residual)
            patches = tuple(view.patch(start, z) for view in self.spectra)
            spectral = np.mean(
                [
                    view.change(patch, squares)
                    for view, patch in zip(self.spectra, patches, strict=True)
                ],
                axis=0,
            )
            w = self.settings.signed_weight
            cost = w * wave + (1 - w) * spectral
            j = int(cost.argmin())
            if best is None or cost[j] / scale < best.cost:
                rendered = Render(start, unit, patches, float(gains[j]), phase, float(cents))
                support = -float(spectral[j]) / max(float(squares[j] * np.dot(unit, unit)), 1.0e-14)
                best = Choice(
                    rendered,
                    float(cost[j]) / scale,
                    float(wave[j]) / scale,
                    float(spectral[j]) / scale,
                    float(GAINS[j]),
                    support,
                )
        return best
