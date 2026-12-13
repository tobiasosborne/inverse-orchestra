"""Short pitch-specific decay profiles around immutable acoustic attacks."""

from functools import lru_cache

import numpy as np
import soundfile as sf
import soxr
from scipy.fft import rfft
from scipy.sparse import csr_matrix

RATE, HOP, WINDOW, FFT = 8000, 80, 768, 2048
TILE = 12
SAMPLES = 96
STEP = 0.025
CENTER = 1e-8


@lru_cache(maxsize=1)
def filters():
    """Power around the first eight harmonics and their local shoulders."""
    pitches = 440 * np.exp2((np.arange(128) - 69) / 12)
    target = pitches[:, None] * np.arange(1, 9)
    width = np.hypot(6.0, 0.013 * target)
    bins = np.rint(target.ravel()[:, None] * (FFT / RATE)).astype(int) + np.arange(-65, 66)
    freq = bins * RATE / FFT
    delta = (freq - target.ravel()[:, None]) / width.ravel()[:, None]
    valid = (bins > 0) & (bins < FFT // 2) & (target.ravel()[:, None] < 0.47 * RATE)

    def build(offset):
        i, j = np.nonzero(valid & (abs(offset) < 2.5))
        w = np.exp(-0.5 * offset[i, j] ** 2)
        w /= np.bincount(i, weights=w)[i]
        return csr_matrix(
            (w.astype(np.float32), (i, bins[i, j])), shape=(target.size, 1 + FFT // 2)
        )

    return build(delta), build(abs(delta) - 2.5)


def scale(contact):
    return np.clip(contact, 0.08, 2.4)


def _track(block, origin, notes):
    x = np.pad(block, ((WINDOW // 2, WINDOW // 2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[::HOP]
    spectrum = rfft(frames * np.hanning(WINDOW).astype("f"), n=FFT, axis=2, workers=1)
    power = np.ascontiguousarray((abs(spectrum) ** 2).mean(axis=1).T)
    pitches, query = np.unique(notes[:, 2].astype(int), return_inverse=True)
    rows = (pitches[:, None] * 8 + np.arange(8)).ravel()
    tone, noise = (np.sqrt(k[rows] @ power).reshape(-1, 8, len(frames)) for k in filters())
    amplitude = np.maximum(tone - 0.62 * noise, 0)

    def sample(offset):
        idx = (
            np.rint((notes[:, 0, None] + offset - origin) * RATE / HOP)
            .astype(int)
            .clip(0, len(frames) - 1)
        )
        return amplitude[query[:, None], :, idx]

    unit = scale(notes[:, 1] - notes[:, 0])
    before = sample([-0.11, -0.07, -0.04]).mean(axis=1)
    onset = sample(np.minimum([0.025, 0.045, 0.075, 0.105], 0.58 * unit[:, None])).mean(axis=1)
    profile = np.maximum(0, onset - 0.45 * before)
    strength = np.maximum(CENTER, (profile * onset).sum(axis=1))
    values = sample(unit[:, None] * (STEP * np.arange(SAMPLES)))
    activity = np.einsum("ntk,nk->nt", values, profile) / strength[:, None]
    return np.minimum(2, activity)


def measure(path, score):
    """Return one relative activity curve for each written event, in row order."""
    notes = np.array([(a.start, a.end, a.pitch) for _, a in score.rows()]).reshape(-1, 3)
    curves = np.empty((len(notes), SAMPLES), np.float32)
    bins = np.floor(notes[:, 0] / TILE).astype(int)
    with sf.SoundFile(path) as file:
        if np.any(notes[:, 0] >= file.frames / file.samplerate):
            raise ValueError("Attack outside recording")
        for group in np.unique(bins):
            origin = max(0, group * TILE - 1)
            file.seek(origin * file.samplerate)
            frames = min(
                file.frames - file.tell(), ((group + 1) * TILE + 7 - origin) * file.samplerate
            )
            x = file.read(int(frames), dtype="float32", always_2d=True)[:, :2]
            if not np.isfinite(x).all():
                raise ValueError("Nonfinite recording")
            if file.samplerate != RATE:
                x = soxr.resample(x, file.samplerate, RATE)
            ids = np.flatnonzero(bins == group)
            curves[ids] = _track(x, origin, notes[ids])
    if not np.isfinite(curves).all():
        raise ValueError("Nonfinite harmonic measurements")
    return curves
