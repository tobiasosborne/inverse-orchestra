"""Differentiable distances between two recordings, shaped (batch, channels or nothing, samples)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .analysis import loudness


def _flat(x):
    return x.reshape(-1, x.shape[-1])


def spectrum(x, size, hop=None):
    w = torch.hann_window(size, device=x.device, dtype=x.dtype)
    z = torch.stft(_flat(x), size, hop or size // 4, window=w, return_complex=True)
    return (z.real.square() + z.imag.square() + 1e-12).sqrt() * (2 / w.sum())


def multiscale(x, y, sizes=(4096, 2048, 1024, 512, 256, 128), floor=1e-4, linear=1.0, log=1.0):
    """Magnitude distance at several window lengths: relative linear error plus log error."""
    total = 0.0
    for size in sizes:
        a, b = spectrum(x, size), spectrum(y, size)
        total = total + linear * (a - b).abs().mean() / b.mean().clamp_min(1e-5)
        total = total + log * F.l1_loss(torch.log(a + floor), torch.log(b + floor))
    return total / len(sizes)


def level(x, y):
    """Mean level error in dB, ignoring frames where both are quiet."""
    a, b = loudness(_flat(x)), loudness(_flat(y))
    w = (torch.maximum(a, b).detach() > -60).to(x.dtype)
    return ((a - b).abs() * w).sum() / w.sum().clamp_min(1)


def default(x, y):
    return multiscale(x, y) + 0.02 * level(x, y)
