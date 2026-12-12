"""Small harmonic mask network for paired and remixed piano and violin examples."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SR = 16000
SIZE = 1024
HOP = 256
FRAMES = 128
CROP = HOP * FRAMES


def block(inputs, outputs, stride=1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(4, outputs),
        nn.SiLU(),
    )


class Splitter(nn.Module):
    """Output one soft violin mask. The piano mask is its complement."""

    def __init__(self):
        super().__init__()
        self.down = nn.ModuleList(
            [
                block(8, 12),
                block(12, 24, (2, 1)),
                block(24, 40, 2),
                block(40, 64, 2),
                block(64, 96, 2),
                block(96, 128, 2),
            ]
        )
        self.up = nn.ModuleList(
            [
                block(128 + 96, 96),
                block(96 + 64, 64),
                block(64 + 40, 40),
                block(40 + 24, 24),
                block(24 + 12, 12),
            ]
        )
        self.head = nn.Conv2d(12, 1, 1)
        k = torch.arange(SIZE // 2)
        self.register_buffer("bins", torch.stack([k // 2, k * 2, k * 3, k // 3]))
        self.register_buffer("coord", torch.log1p(k.float()) / 3 - 1)

    def inputs(self, mag):
        x = mag[:, :-1]
        scaled = torch.log1p(12 * x / (x.square().mean((1, 2), keepdim=True).sqrt() + 1e-6))
        harm = scaled[:, self.bins.clamp_max(SIZE // 2 - 1)] * (self.bins < SIZE // 2)[:, :, None]
        before = F.pad(scaled[:, :, :-1], (1, 0))
        avg = F.avg_pool2d(scaled[:, None], (1, 13), stride=1, padding=(0, 6))[:, 0]
        coord = self.coord[:, None].expand_as(scaled)
        return torch.cat(
            [torch.stack((scaled, scaled - before, scaled - avg, coord), dim=1), harm], dim=1
        )

    def forward(self, mag):
        x = self.inputs(mag).contiguous(memory_format=torch.channels_last)
        hidden = []
        for layer in self.down:
            x = layer(x)
            hidden.append(x)
        for layer, skip in zip(self.up, reversed(hidden[:-1]), strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = layer(torch.cat((x, skip), dim=1))
        logits = self.head(x).float()[:, 0]
        return torch.cat([logits, logits[:, -1:]], dim=1)


def spectrum(x):
    win = torch.hann_window(SIZE, device=x.device)
    return torch.stft(
        x, n_fft=SIZE, hop_length=HOP, window=win, return_complex=True, pad_mode="constant"
    )


def training_loss(model, target):
    batch, parts, n = target.shape
    freq = spectrum(target.reshape(batch * parts, n)).reshape(batch, parts, SIZE // 2 + 1, -1)
    piano, violin = freq.abs().unbind(dim=1)
    mag = freq.sum(dim=1).abs()
    weight = (piano + violin).clamp_min(1e-7) ** 0.55
    truth = violin.square() / (piano.square() + violin.square() + 1e-12)
    logits = model(mag)
    error = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    entropy = (weight * error).sum((1, 2)) / weight.sum((1, 2))
    mask = logits.sigmoid()
    error = (mask * mag - violin).abs() + ((1 - mask) * mag - piano).abs()
    absolute = error.sum((1, 2)) / (piano + violin).sum((1, 2)).clamp_min(1e-7)
    return (entropy + 0.6 * absolute).mean()


@torch.inference_mode()
def separate(model, audio):
    """Overlapping masks preserve mixture phase and sum to the original waveform."""
    if audio.ndim != 1 or not len(audio):
        raise ValueError("Expected mono waveform")
    device = model.coord.device
    x = torch.as_tensor(audio, dtype=torch.float32, device=device)
    spec = spectrum(x)
    n = spec.shape[-1]
    mag = F.pad(spec.abs(), (FRAMES // 2, FRAMES))
    mask = torch.zeros_like(mag)
    weight = torch.zeros(mag.shape[-1], device=device)
    window = torch.hann_window(FRAMES, device=device)
    for indices in np.array_split(np.arange(0, n + 1, FRAMES // 2), n // (12 * FRAMES) + 1):
        batch = torch.stack([mag[:, k : k + FRAMES] for k in indices])
        result = model(batch).sigmoid() * window[None, None, :]
        for k, r in zip(indices, result, strict=True):
            weight[k : k + FRAMES] += window
            mask[:, k : k + FRAMES] += r
    g = slice(FRAMES // 2, FRAMES // 2 + n)
    ratio = mask[:, g] / weight[g].clamp_min(1e-8)
    violin = torch.istft(
        spec * ratio,
        n_fft=SIZE,
        hop_length=HOP,
        window=torch.hann_window(SIZE, device=device),
        length=len(audio),
    )
    return torch.stack([x - violin, violin]).cpu().numpy()
