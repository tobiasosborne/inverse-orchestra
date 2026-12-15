"""Differentiable signal processing shared by every voice."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .signal import HOP, SR


def db_to_amp(db):
    return torch.exp(db * (math.log(10) / 20))


def amp_to_db(x, floor=1e-6):
    return 20 * torch.log10(x.clamp_min(floor))


def upsample(x, hop=HOP):
    """Linear interpolation of (batch, frames, ...) to (batch, frames * hop, ...)."""
    nxt = torch.cat([x[:, 1:], x[:, -1:]], 1)
    w = torch.arange(hop, device=x.device, dtype=x.dtype) / hop
    w = w.view(1, 1, hop, *([1] * (x.dim() - 2)))
    y = x[:, :, None] * (1 - w) + nxt[:, :, None] * w
    return y.reshape(x.shape[0], -1, *x.shape[2:])


def phase(f0, start=0.0):
    """Cycles (not radians) at audio rate, wrapped to keep single precision accurate."""
    cycles = torch.cumsum(upsample(f0).double() / SR, 1) + start
    return cycles


def harmonics(f0, amps, start=0.0, chunk=16):
    """Sum of sinusoids at k * f0. amps is (batch, frames, K) peak amplitude. Returns (batch, samples)."""
    cycles = phase(f0, start)
    k = torch.arange(1, amps.shape[-1] + 1, device=f0.device, dtype=f0.dtype)
    keep = torch.sigmoid((0.47 * SR - f0[..., None] * k) / 120)  # fade out below Nyquist
    amps = amps * keep
    out = 0
    for i in range(0, len(k), chunk):
        kk = k[i : i + chunk]
        angle = torch.remainder(cycles[..., None] * kk.double(), 1.0).to(f0.dtype)
        out = out + (torch.sin(2 * math.pi * angle) * upsample(amps[..., i : i + chunk])).sum(-1)
    return out


def noise(mags, seed=None, n_fft=4 * HOP):
    """White noise shaped by (batch, frames, bands) magnitudes on a linear frequency axis to Nyquist.

    A flat magnitude of 1 gives unit variance. Returns (batch, samples).
    """
    b, t = mags.shape[:2]
    gen = None
    if seed is not None:
        gen = torch.Generator(device=mags.device).manual_seed(int(seed))
    white = torch.randn(b, t * HOP, device=mags.device, dtype=mags.dtype, generator=gen)
    window = torch.hann_window(n_fft, device=mags.device, dtype=mags.dtype)
    spec = torch.stft(white, n_fft, HOP, window=window, return_complex=True)
    shape = F.interpolate(mags, size=n_fft // 2 + 1, mode="linear", align_corners=True)
    shape = torch.cat([shape, shape[:, -1:]], 1).transpose(1, 2)
    return torch.istft(spec * shape, n_fft, HOP, window=window, length=t * HOP)


def convolve(x, ir):
    """Causal FFT convolution along the last axis, cut to the length of x."""
    n = x.shape[-1] + ir.shape[-1] - 1
    size = 1 << (n - 1).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(x, size) * torch.fft.rfft(ir, size), size)
    return y[..., : x.shape[-1]]


def log_points(count, low=40.0, high=SR / 2):
    return torch.logspace(math.log10(low), math.log10(high), count)


def interp(x, xp, fp):
    """Piecewise linear interpolation of fp(..., P) given at sorted xp (P,), evaluated at x (any shape).

    With fp one-dimensional the result has the shape of x. Otherwise x must be one-dimensional
    and the result is fp.shape[:-1] + x.shape.
    """
    i = torch.searchsorted(xp, x.detach().contiguous()).clamp(1, len(xp) - 1)
    w = ((x - xp[i - 1]) / (xp[i] - xp[i - 1])).clamp(0, 1)
    return fp[..., i - 1] * (1 - w) + fp[..., i] * w


def shape_spectrum(x, curve_db, points_hz):
    """Filter x (batch, channels, samples) by a smooth zero-phase curve given in dB at log-spaced points."""
    n = x.shape[-1]
    size = 1 << (n + SR // 4).bit_length()
    f = torch.fft.rfftfreq(size, 1 / SR, device=x.device).clamp_min(1.0)
    gain = db_to_amp(interp(torch.log(f), torch.log(points_hz), curve_db))
    return torch.fft.irfft(torch.fft.rfft(x, size) * gain, size)[..., :n]
