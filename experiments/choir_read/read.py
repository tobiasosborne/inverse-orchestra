"""Waveform-only multivoice evidence on a shared 25 Hz concert clock."""

from dataclasses import dataclass

import numpy as np
import soxr
import torch

from experiments.lied.audio import prepare
from experiments.singing import FPS, FRAMES, HOP, RATE, SAMPLES

from .model import KEYS, load, observe, posterior

SHIFTS = (0, -3, 3, -6)


@dataclass(frozen=True)
class Evidence:
    roles: np.ndarray
    keys: np.ndarray
    count: np.ndarray

    def values(self):
        return self.roles, self.keys, self.count

    def pack(self):
        return np.concatenate([a.reshape(-1, self.keys.shape[-1]) for a in self.values()])

    @classmethod
    def unpack(cls, row):
        n = row.shape[-1]
        cut = 4 * (KEYS + 1)
        if row.shape != (cut + KEYS + 5, n) or n == 0 or not np.isfinite(row).all():
            raise ValueError("Invalid SATB evidence")
        return cls(row[:cut].reshape(4, KEYS + 1, n), row[cut : cut + KEYS], row[cut + KEYS :])


def restore(heard, shift, n):
    """Return all four roles, their rests and the shared set to original time."""
    ratio = 2 ** (shift / 12)
    values = heard.pack()
    pos = np.minimum(np.arange(n) / ratio, values.shape[1] - 1)
    i = pos.astype(int)
    delta = (pos - i).astype(np.float32)
    data = Evidence.unpack(
        (1 - delta) * values[:, i] + delta * values[:, np.minimum(i + 1, values.shape[1] - 1)]
    )
    if not shift:
        return data
    valid = np.arange(KEYS)
    keep = valid[(valid + shift >= 0) & (valid + shift < KEYS)]
    roles = np.zeros_like(data.roles)
    keys = np.zeros_like(data.keys)
    keys[keep] = data.keys[keep + shift]
    roles[:, 1 + keep] = data.roles[:, 1 + keep + shift]
    roles[:, 0] = np.maximum(0, 1 - roles[:, 1:].sum(1))
    return Evidence(roles, keys, data.count)


class Reader:
    """Supply explicit local (path, SHA-256) pairs for the full input-feature models."""

    def __init__(self, weights, device="cpu", batch=8):
        if not weights or batch < 1:
            raise ValueError("Missing models or invalid batch size")
        self.models = tuple(load(path, key, device) for path, key in weights)
        self.device = device
        self.batch = batch

    @torch.no_grad()
    def blocks(self, audio):
        x = torch.from_numpy(np.asarray(audio, np.float32)).to(self.device)
        z = observe(x).contiguous(memory_format=torch.channels_last)
        out = [posterior(model(z)) for model in self.models]
        return tuple(torch.stack(lane).mean(0).cpu().numpy() for lane in zip(*out, strict=True))

    def measure(self, x, n):
        starts = np.arange(0, max(n - FRAMES, 0) + 1, FRAMES // 2)
        if starts[-1] + FRAMES < n:
            starts = np.r_[starts, n - FRAMES]
        padded = np.pad(x, (0, max(0, starts[-1] * HOP + SAMPLES - len(x))))
        ramp = np.minimum(1, np.minimum(np.arange(FRAMES) + 1, np.arange(FRAMES, 0, -1)) / 48) ** 2
        weight = np.zeros(n)
        accum = np.zeros((4 * (KEYS + 1) + KEYS + 5, n), np.float32)
        for i in range(0, len(starts), self.batch):
            idx = starts[i : i + self.batch]
            windows = np.stack([padded[t * HOP : t * HOP + SAMPLES] for t in idx])
            for t, values in zip(idx, zip(*self.blocks(windows), strict=True), strict=True):
                clip = min(FRAMES, n - t)
                accum[:, t : t + clip] += ramp[:clip] * Evidence(*values).pack()[:, :clip]
                weight[t : t + clip] += ramp[:clip]
        accum /= weight
        return Evidence.unpack(accum.clip(0, 1))

    def listen(self, audio, sr, shifts=SHIFTS):
        x, n = prepare(audio, sr)
        if not shifts or shifts[0] != 0:
            raise ValueError("The first view must be at concert pitch")
        for shift in shifts:
            wave = soxr.resample(x, RATE * 2 ** (shift / 12), RATE) if shift else x
            count = (len(wave) * FPS + RATE - 1) // RATE
            yield restore(self.measure(wave, count), shift, n)

    def exercises(self, waves, shifts=SHIFTS):
        """Amortize several separate eight-second exercises without joining clips."""
        if waves.ndim != 2 or waves.shape[1] != SAMPLES:
            raise ValueError("Expected independent training-length windows")
        total = None
        nominal = None
        for shift in shifts:
            clips = (
                np.stack([soxr.resample(x, RATE * 2 ** (shift / 12), RATE) for x in waves])
                if shift
                else waves
            )
            n = (clips.shape[1] * FPS + RATE - 1) // RATE
            starts = (0, n - FRAMES) if n > FRAMES else (0,)
            padded = np.pad(
                clips, ((0, 0), (0, max(0, starts[-1] * HOP + SAMPLES - clips.shape[1])))
            )
            values = np.zeros((len(waves), 4 * (KEYS + 1) + KEYS + 5, n), np.float32)
            weights = np.zeros(n)
            ramp = (
                np.minimum(1, np.minimum(np.arange(FRAMES) + 1, np.arange(FRAMES, 0, -1)) / 48) ** 2
            )
            for t in starts:
                length = min(FRAMES, n - t)
                chunk = padded[:, t * HOP : t * HOP + SAMPLES]
                for i in range(0, len(chunk), self.batch):
                    arrays = self.blocks(chunk[i : i + self.batch].copy())
                    for j, row in enumerate(zip(*arrays, strict=True), i):
                        values[j, :, t : t + length] += (
                            Evidence(*row).pack()[:, :length] * ramp[:length]
                        )
                weights[t : t + length] += ramp[:length]
            restored = np.stack(
                [
                    restore(Evidence.unpack(v), shift, FRAMES).pack()
                    for v in values / weights.astype(np.float32)
                ]
            )
            if shift == 0:
                nominal = restored.copy()
            total = restored if total is None else total + restored
        return nominal, total / len(shifts)
