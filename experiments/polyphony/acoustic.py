"""Measure masked harmonics, spatial spread and the acoustic shape of a repeated attack."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft

from experiments.provenance import file_sha256
from experiments.resonance.observe import BANK, RATE, TILE, Calibration, block, profiles, read_block

from .pool import neighborhood, reduce, windows


def near_mono(path):
    """Treat a duplicated channel, including a fixed gain change, as one observation."""
    with sf.SoundFile(path) as f:
        if f.channels == 1:
            return True
        gram = np.zeros((2, 2))
        span = min(len(f), 2 * f.samplerate)
        for start in np.unique(np.linspace(0, len(f) - span, 8, dtype=int)):
            f.seek(int(start))
            x = f.read(span, always_2d=True)[:, :2]
            x -= x.mean(axis=0)
            gram += x.T @ x
    if gram.diagonal().min() < max(1e-10, 1e-5 * gram.diagonal().max()):
        return True
    return gram[0, 1] / np.sqrt(gram[0, 0] * gram[1, 1]) >= 0.995


def transient(x, offset, notes):
    """Short time scale around the main onset. Designed for close repeated pitches."""
    x = x.mean(axis=1)
    centers = np.rint((notes[:, 0] - offset) * RATE).astype(int)
    delta = np.arange(-10, 11) * 128
    start = centers[:, None] + delta[None, :]
    # FFT of 32 ms frames, centred on each proposal rather than on the global clock.
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (256, 256)), 512)
    mag = abs(rfft(frames[start.clip(0, len(x) - 1)] * np.hanning(512).astype(np.float32), axis=-1))
    freq = 440 * np.exp2((notes[:, 2] - 69) / 12)
    bins = np.rint(freq[:, None] * np.arange(1, 11) * 512 / RATE).astype(int)
    local = mag[
        np.arange(len(notes))[:, None, None],
        np.arange(len(delta))[None, :, None],
        bins[:, None, :].clip(0, 256),
    ]
    local *= bins[:, None, :] < 245
    peak = np.max(local, axis=(1, 2), keepdims=True)
    env = (local / (peak + 1e-8)) ** 0.65
    flux = np.maximum(0, env[:, 2:] - env[:, :-2])
    energy = np.sqrt(np.sum(env**2, axis=2))
    onset = np.sqrt(np.sum(flux**2, axis=2))
    j = onset[:, 4:15].argmax(axis=1) + 4
    dt = (j - 9) * 0.008
    raw = np.sqrt((mag**2).sum(axis=2))
    dynamic = raw / (np.max(raw, axis=1, keepdims=True) + 1e-8)
    return np.column_stack(
        [
            dt,
            onset[np.arange(len(notes)), j],
            onset[:, 8:11].mean(axis=1),
            onset[:, :5].max(axis=1),
            onset[:, -5:].max(axis=1),
            energy[:, 10] - energy[:, 4],
            energy[:, 14] - energy[:, 8],
            energy[:, 18] - energy[:, 12],
            energy[:, ::4],
            dynamic[:, ::4],
        ]
    ).astype(np.float32)


def physical(path, notes, context, mono, bank):
    kernels = profiles(bank)
    body = np.empty((len(notes), 108), np.float32)
    parts = np.empty((len(notes), 12, 16), np.float32)
    shape = np.empty((len(notes), 20), np.float32)
    bucket = (notes[:, 0] // TILE).astype(int)
    with sf.SoundFile(path) as f:
        duration = f.frames / f.samplerate
        for b in np.unique(bucket):
            left = max(0.0, b * TILE - 0.40)
            right = min(duration, (b + 1) * TILE + 0.85)
            x = read_block(f, left, right)
            if mono:
                x = x.mean(axis=1, keepdims=True)
            active = context[(context[:, 0] < right + 0.1) & (context[:, 1] > left - 0.12)]
            rows = np.flatnonzero(bucket == b)
            for i in range(0, len(rows), 256):
                ids = rows[i : i + 256]
                body[ids], parts[ids] = block(x, left, notes[ids], active, kernels, Calibration())
                shape[ids] = transient(x, left, notes[ids])
    return np.column_stack([body, shape]), parts


@dataclass(frozen=True)
class Observations:
    meta: np.ndarray
    support: np.ndarray
    prior: np.ndarray
    present: np.ndarray
    base: np.ndarray
    local: np.ndarray
    hidden: np.ndarray
    motion: np.ndarray
    body: np.ndarray
    section: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(**{k: z[k] for k in cls.__annotations__})


def batches(blocks, weights, *, audio_path, mono, bank=BANK):
    """The central ownership interval has enough margin for pulse and neighbor context."""
    if file_sha256(Path(audio_path)) != str(blocks[0]["sha256"]):
        raise ValueError("Detector and audio disagree")
    for left, right, subset in windows(blocks):
        group = reduce(subset, weights, mono)
        if group is None:
            continue
        take = (group.meta[:, 0] >= left) & (group.meta[:, 0] < right)
        if not np.any(take):
            continue
        notes = group.meta[:, :3]
        body, section = physical(audio_path, notes[take], notes, mono, bank)
        motion = neighborhood(group)[take]
        attrs = {
            k: getattr(group, k)[take]
            for k in ("meta", "support", "prior", "present", "base", "local", "hidden")
        }
        yield Observations(**attrs, motion=motion, body=body, section=section)
