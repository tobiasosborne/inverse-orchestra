"""Measure controls from audio: level, pitch, voicing, harmonic levels, notes."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .dsp import amp_to_db
from .signal import FPS, HOP, SR

SILENCE = -80.0


def frames_of(x, size, hop):
    """(batch, samples) to (batch, samples // hop, size), frame i centred on sample i * hop."""
    count = x.shape[-1] // hop
    x = F.pad(x, (size // 2, size))
    return x.unfold(-1, size, hop)[:, :count]


def loudness(x, size=1024):
    """RMS level in dB for every control frame. Differentiable. x is (batch, samples)."""
    w = torch.hann_window(size, device=x.device, dtype=x.dtype)
    power = F.conv1d(
        F.pad(x.square()[:, None], (size // 2, size)), (w / w.sum())[None, None], stride=HOP
    )
    return 10 * torch.log10(power[:, 0, : x.shape[-1] // HOP] + 10 ** (SILENCE / 10))


def _difference(x, low, high, hop, size=2048):
    """Normalised YIN difference function, (frames, lags)."""
    lag = int(SR / low)
    w = size - lag
    fr = frames_of(x[None], size, hop)[0]
    n = 2 * size
    head = fr[:, :w]
    corr = torch.fft.irfft(torch.fft.rfft(head, n).conj() * torch.fft.rfft(fr, n), n)[:, : lag + 1]
    csum = F.pad(fr.square().cumsum(1), (1, 0))
    tail = csum[:, w : w + lag + 1] - csum[:, : lag + 1]
    d = (csum[:, w : w + 1] + tail - 2 * corr).clamp_min(0)
    d[:, 0] = 0
    k = torch.arange(1, lag + 1, device=x.device)
    norm = torch.ones_like(d)
    norm[:, 1:] = d[:, 1:] * k / d[:, 1:].cumsum(1).clamp_min(1e-9)
    return norm


@torch.no_grad()
def track_f0(x, low=32.0, high=2400.0, hop=2 * HOP, candidates=8, block=4096, octave=0.05):
    """YIN candidates joined by a Viterbi path. x is (samples,). Returns f0 and voicing at FPS."""
    level = loudness(x[None])[0][:: hop // HOP].cpu().numpy()
    freqs, costs = [], []
    total = x.shape[-1] // hop
    for i in range(0, total, block):
        a, b = i * hop - 4096, min(total, i + block) * hop + 4096
        piece = F.pad(x[max(0, a) : b], (max(0, -a), max(0, b - x.shape[-1])))
        d = _difference(piece, low, high, hop)[4096 // hop + (4096 % hop > 0) :][
            : min(block, total - i)
        ]
        first = int(SR / high)
        mid = d[:, 1:-1]
        valley = (mid <= d[:, :-2]) & (mid < d[:, 2:])
        valley[:, : first - 1] = False
        # Parabola through each valley. Multiples of the true period fit equally well,
        # so longer periods pay a little per octave.
        l, r = d[:, :-2], d[:, 2:]
        bend = (l - 2 * mid + r).clamp_min(1e-6)
        shift = (0.5 * (l - r) / bend).clamp(-0.5, 0.5)
        depth = (mid - 0.25 * (l - r) * shift).clamp_min(0)
        lag = torch.arange(1, mid.shape[1] + 1, device=x.device)
        biased = depth + octave * torch.log2(lag / first)
        cost, at = torch.where(valley, biased, torch.full_like(mid, 9.0)).topk(
            candidates, 1, largest=False
        )
        freqs.append((SR / (at + 1 + shift.gather(1, at))).cpu().numpy())
        costs.append(cost.cpu().numpy())
    freqs, costs = np.concatenate(freqs), np.concatenate(costs)
    n = len(freqs)
    level = np.resize(level, n) if len(level) < n else level[:n]
    local = costs
    quiet = level < max(-62.0, np.percentile(level, 95) - 42)
    rest = np.where(quiet, 0.0, 0.42)
    local = np.where(quiet[:, None], 2.0, local)
    log = np.log2(freqs)
    score = np.append(local[0], rest[0])
    back = np.zeros((n, candidates + 1), np.int8)
    for t in range(1, n):
        jump = np.abs(log[t][:, None] - log[t - 1][None])
        move = np.minimum(1.2 * jump, 0.5)
        trans = np.full((candidates + 1, candidates + 1), 0.18)
        trans[:-1, :-1] = move
        trans[-1, -1] = 0
        step = score[None] + trans
        back[t] = step.argmin(1)
        score = step[np.arange(candidates + 1), back[t]] + np.append(local[t], rest[t])
        score -= score.min()
    path = np.zeros(n, int)
    path[-1] = score.argmin()
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t][path[t]]
    voiced = path < candidates
    f = np.where(voiced, freqs[np.arange(n), path.clip(max=candidates - 1)], np.nan)
    out = np.arange(x.shape[-1] // HOP) * HOP / hop
    nearest = np.minimum(np.round(out).astype(int), n - 1)
    v = voiced[nearest].astype(np.float32)
    if not voiced.any():
        return np.full(len(out), 220.0, np.float32), v
    good = np.flatnonzero(voiced)
    filled = np.exp2(np.interp(out, good, np.log2(f[good])))
    return filled.astype(np.float32), v


def harmonic_levels(x, f0, count=16, size=2048, every=10):
    """Level in dB of the first `count` harmonics. x (batch, samples), f0 (batch, frames)."""
    w = torch.hann_window(size, device=x.device, dtype=x.dtype)
    fr = frames_of(x, size, HOP * every) * w
    f = f0[:, ::every][:, : fr.shape[1]]
    fr = fr[:, : f.shape[1]]
    k = torch.arange(1, count + 1, device=x.device, dtype=x.dtype)
    t = (torch.arange(size, device=x.device, dtype=x.dtype) - size // 2) / SR
    angle = 2 * math.pi * f[..., None, None] * k[:, None] * t  # batch, frames, k, size
    re = (fr[:, :, None] * torch.cos(angle)).sum(-1)
    im = (fr[:, :, None] * torch.sin(angle)).sum(-1)
    amp = 2 * (re.square() + im.square() + 1e-12).sqrt() / w.sum()
    return amp_to_db(amp), (f[..., None] * k < 0.46 * SR)


def segment(f0, voicing, level, shortest=0.06, split=0.6, dip=9.0):
    """Notes from tracked controls: runs of steady pitch, cut at jumps and at level dips."""
    midi = 69 + 12 * np.log2(np.maximum(f0, 1e-3) / 440)
    rows, n, i = [], len(f0), 0
    while i < n:
        if voicing[i] < 0.5:
            i += 1
            continue
        j, centre = i + 1, midi[i]
        while j < n and voicing[j] > 0.5:
            recent = np.median(midi[max(i, j - 40) : j])
            if abs(midi[min(n - 1, j + 4)] - recent) > split and abs(midi[j] - recent) > split:
                break
            if (
                j - i > 25
                and level[j] < level[max(i, j - 25) : j].max() - dip
                and (level[j : j + 25].max() > level[j] + dip)
            ):
                break
            j += 1
        if (j - i) / FPS >= shortest:
            centre = float(np.median(midi[i:j]))
            rows.append((i / FPS, j / FPS, centre, float(np.percentile(level[i:j], 75))))
        i = max(j, i + 1)
    return np.array(rows, np.float32).reshape(-1, 4)
