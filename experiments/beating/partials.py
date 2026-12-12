"""Complex baseband signals for individual partials of a candidate pitch."""

from dataclasses import dataclass

import numpy as np
import soundfile as sf
import soxr
from scipy.fft import ifft, rfft

RATE = 16000
SIZE = 16384
HOP = 32
FPS = RATE // HOP
WIDTH = SIZE // HOP
LEAD = 48
FRAMES = 320
PARTIALS = np.arange(1, 15)
MAX_FREQ = 4900
TILE = 12
EPS = 1e-10


@dataclass(frozen=True)
class Field:
    f0: np.ndarray
    samples: np.ndarray
    weights: np.ndarray
    window: np.ndarray
    duration: np.ndarray
    clean: np.ndarray
    energy: np.ndarray


def hz(pitch):
    return 440 * np.exp2((pitch - 69) / 12)


def signals(path, notes):
    """Bound waveform memory even for a long performance with sparse events."""
    with sf.SoundFile(path) as file:
        seconds = file.frames / file.samplerate
        if notes[:, 0].max() >= seconds:
            raise ValueError("Candidate onset outside recording")
        bins = np.floor(notes[:, 0] / TILE).astype(int)
        for group in np.unique(bins):
            # Integer seconds keep resampling and the pitch grid aligned.
            origin = group * TILE - 1
            file.seek(max(0, origin) * file.samplerate)
            frames = min(file.frames - file.tell(), (TILE + 2 + min(0, origin)) * file.samplerate)
            x = file.read(int(frames), always_2d=True, dtype="float32")
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite mixture")
            # Downmix, falling back to the strongest channel in a nearly
            # antiphase recording. Do this before resampling each tile.
            mono = x.mean(axis=1)
            if x.shape[1] > 1:
                power = np.mean(x * x, axis=0)
                if np.mean(mono * mono) < 0.01 * power.max():
                    mono = x[:, power.argmax()]
            x = mono
            if file.samplerate != RATE:
                x = soxr.resample(x, file.samplerate, RATE)
            x = np.pad(x, (max(0, -origin) * RATE, SIZE))
            views = np.lib.stride_tricks.sliding_window_view(x, SIZE)
            ids = np.flatnonzero(bins == group)
            # Find simultaneous pitched competitors once per tile.
            context = notes[(notes[:, 0] < origin + TILE + 2) & (notes[:, 1] > origin + 1)]
            for j in range(0, len(ids), 24):
                ix = ids[j : j + 24]
                start = np.rint((notes[ix, 0] - origin) * RATE).astype(int) - LEAD * HOP
                yield ix, views[start], context


def _isolation(query, context, centers):
    """Downweight partials shared with a different detected pitch, e.g. an octave."""
    result = np.ones_like(centers)
    for k, (a, b, p) in enumerate(query):
        b = min(b, a + FRAMES / FPS)
        lo = np.maximum(a, context[:, 0])
        hi = np.minimum(b, context[:, 1])
        overlap = np.maximum(0, hi - lo) / (b - a)
        other = (overlap > 0) & (abs(context[:, 2] - p) > 0.5)
        if not np.any(other):
            continue
        root = hz(context[other, 2, None])
        partial = centers[k]
        neighbor = np.maximum(1, np.rint(partial / root)) * root
        width = np.hypot(12, partial * 0.014)
        influence = overlap[other, None] * np.exp(-0.5 * ((neighbor - partial) / width) ** 2)
        result[k] = 1 - 0.95 * influence.max(axis=0)
    return result


def extract(audio, notes, context):
    """Narrow band extraction by heterodyning, with exact carrier phase.

    The inverse FFT uses only bins around each partial. Its origin is the
    nearest frequency bin. Correct the remaining fractional-bin rotation
    before comparing partials, including under non-integer tuning.
    """
    f0 = hz(notes[:, 2])
    freq = f0[:, None] * PARTIALS
    valid = freq < MAX_FREQ
    target = freq * SIZE / RATE
    center = np.rint(target).astype(int)
    offsets = np.fft.fftfreq(WIDTH) * WIDTH
    bins = center[:, :, None] + offsets.astype(int)
    error = (bins - target[:, :, None]) * RATE / SIZE
    sigma = np.minimum(np.hypot(16, 0.023 * freq), np.minimum(0.26 * f0[:, None], 110))
    filt = np.exp(-0.5 * (error / sigma[:, :, None]) ** 2)
    filt *= (bins > 0) & (bins < SIZE // 2) & valid[:, :, None]
    spectrum = rfft(audio, axis=-1, workers=1)
    local = spectrum[np.arange(len(notes))[:, None, None], bins.clip(0, SIZE // 2)]
    signals = ifft(local * filt.astype(np.float32), axis=-1, workers=1)
    time = np.arange(LEAD, LEAD + FRAMES)
    drift = 2j * np.pi * (center - target)[:, :, None] * (time / WIDTH)
    z = signals[:, :, time] * (2 / HOP) * np.exp(drift).astype(np.complex64)
    # Trim attack noise and releases. Keep a minimum support on brief
    # candidates rather than returning NaNs when a note is shorter than a hop.
    duration = np.clip(notes[:, 1] - notes[:, 0], 0.046, FRAMES / FPS)
    t = (np.arange(FRAMES) + 0.5) / FPS
    u = t / duration[:, None]
    window = np.clip((u - 0.06) * 6, 0, 1) * np.clip((0.98 - u) * 6, 0, 1)
    window = (window / window.sum(axis=1, keepdims=True)).astype(np.float32)
    energy = np.einsum("bht,bt->bh", abs(z) ** 2, window)
    isolation = _isolation(notes, context, freq)
    # Compress the level range to keep quieter partials informative.
    raw = np.sqrt(energy) * valid
    clean = (raw * isolation).sum(axis=1) / (EPS + raw.sum(axis=1))
    w = raw * isolation
    w = w / np.maximum(EPS, w.sum(axis=1, keepdims=True))
    return Field(f0, z, w, window, duration, clean, energy)
