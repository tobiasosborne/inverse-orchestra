"""Losses on literal signed samples, compressed STFT power and stereo energy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import hann

# The fitting and diagnostic windows differ by half an octave in time.
RESOLUTIONS = (0.008, 0.032, 0.128)
CHECK_RESOLUTIONS = tuple(t * np.sqrt(2) for t in RESOLUTIONS)


def read_audio(path, sample_rate, origin, samples):
    """Read only the stated interval on the score's native clock, with no delay search."""
    import soundfile as sf
    import soxr

    with sf.SoundFile(Path(path)) as f:
        if f.channels not in (1, 2):
            raise ValueError("Expected mono or stereo recording")
        first = round(origin * f.samplerate / sample_rate)
        count = round(samples * f.samplerate / sample_rate)
        if first < 0 or count <= 0 or first + count > len(f):
            raise ValueError("Requested interval extends outside recording")
        f.seek(first)
        z = f.read(count, dtype="float32", always_2d=True)
        if f.samplerate != sample_rate:
            z = soxr.resample(z, f.samplerate, sample_rate, quality="HQ")
    if len(z) != samples:
        raise ValueError("Unexpected resampled interval length")
    return z


def _audio(x):
    v = np.asarray(x, np.float32)
    if v.ndim == 1:
        v = v[:, None]
    if v.ndim != 2 or v.shape[1] not in (1, 2) or not v.size or not np.isfinite(v).all():
        raise ValueError("Expected finite audio, samples by channels")
    return v


def _energy(y):
    return float(np.sum(y * y, dtype=np.float64))


def _contour(y, size):
    """Independent 60 ms amplitude envelopes for each channel."""
    z = np.pad(y, ((0, -len(y) % size), (0, 0))).reshape(-1, size, y.shape[1])
    return np.sqrt(np.sum(z * z, axis=1, dtype=np.float64))


def _image(y):
    if y.shape[1] == 1:
        return np.zeros(2)
    a, b = y.T
    return np.arctan2(np.sqrt([_energy(a - b), _energy(a)]), np.sqrt([_energy(a + b), _energy(b)]))


def _spectrum(x, window):
    """Return the fourth root of STFT power, with half-window hops."""
    n = len(window)
    y = np.pad(x.T, ((0, 0), (n // 2, n // 2)))
    frames = np.lib.stride_tricks.sliding_window_view(y, n, axis=1)[:, :: n // 2]
    z = rfft(frames * window, axis=-1, workers=1)
    return np.sqrt(np.abs(z))


@dataclass(frozen=True)
class Metrics:
    signed: float
    nmse: float
    power: float
    shape: float
    contour: float
    image: float
    correlation: float
    level_db: float

    @property
    def spectral(self):
        return 0.76 * self.power + 0.15 * self.contour + 0.09 * self.image

    @property
    def hybrid(self):
        return 0.22 * self.signed + 0.78 * self.spectral

    def as_dict(self):
        return {**vars(self), "hybrid": self.hybrid, "spectral": self.spectral}


class Criterion:
    """Cache only training statistics and target spectra for repeated comparisons."""

    def __init__(self, target, sample_rate, *, windows=RESOLUTIONS):
        self.target = _audio(target)
        self.energy = _energy(self.target)
        if self.energy < 1e-14:
            raise ValueError("The target is silent")
        self.block = max(1, round(0.06 * sample_rate))
        self.contour = _contour(self.target, self.block)
        self.image = _image(self.target)
        self.scales = []
        for duration in windows:
            window = hann(2 * max(8, round(duration * sample_rate / 2)), sym=False).astype(
                np.float32
            )
            spectrum = _spectrum(self.target, window)
            self.scales.append((window, spectrum, _energy(spectrum)))
        if not self.scales:
            raise ValueError("Expected at least one spectral resolution")

    def channels(self, x):
        z = _audio(x)
        if self.target.shape[1] == 1 and z.shape[1] == 2:
            z = z.mean(axis=1, keepdims=True)
        if z.shape != self.target.shape:
            raise ValueError("Recording and render must share an exact sample grid")
        return z

    def coherence(self, x, sample_rate):
        """Unadjusted signed cosines in active, disjoint quarter-second blocks."""
        y = self.channels(x)
        width = round(0.25 * sample_rate)

        def rows(z):
            return np.pad(z, ((0, -len(z) % width), (0, 0))).reshape(-1, width * z.shape[1])

        a, b = rows(self.target), rows(y)
        er = np.sum(a * a, axis=1, dtype=np.float64)
        ey = np.sum(b * b, axis=1, dtype=np.float64)
        both = (er > 1e-4 * er.max()) & (ey > 1e-4 * ey.max())
        return (np.sum(a * b, axis=1, dtype=np.float64)[both] / np.sqrt(er[both] * ey[both])).clip(
            -1, 1
        )

    def raw(self, x):
        """Conventional reference-normalized mean square for the signed-only control."""
        return _energy(self.channels(x) - self.target) / self.energy

    def measure(self, x):
        y = self.channels(x)
        partial = _energy(y)
        total = self.energy + partial
        # Square literal signed differences. The symmetric denominator
        # avoids rewarding a silent mix of unrelated-phase carriers.
        error = _energy(y - self.target)
        corr = (total - error) / (2 * np.sqrt(max(1e-30, self.energy * partial))) if partial else 0
        env = _energy(_contour(y, self.block) - self.contour) / total
        angle = _image(y)
        image = np.sin(angle - self.image) ** 2
        spectral = []
        shape = []
        for window, ref, er in self.scales:
            est = _spectrum(y, window)
            ey = _energy(est)
            diff = _energy(est - ref)
            spectral.append(diff / max(er + ey, 1e-20))
            # Cosine distance removes a single frequency-independent scale
            # from each spectrum for diagnosis only. Playback stays fixed.
            dot = (er + ey - diff) / 2
            shape.append(max(0.0, 1 - dot / np.sqrt(max(er * ey, 1e-30))))
        return Metrics(
            signed=error / total,
            nmse=error / self.energy,
            power=float(np.mean(spectral)),
            shape=float(np.mean(shape)),
            contour=env,
            image=float(np.mean(image)),
            correlation=float(np.clip(corr, -1, 1)),
            level_db=float(10 * np.log10(max(partial / self.energy, 1e-14))),
        )


def measure(target, render, sample_rate, *, windows=RESOLUTIONS):
    return Criterion(target, sample_rate, windows=windows).measure(render)
