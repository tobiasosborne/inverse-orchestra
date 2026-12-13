"""A harmonic singing reader with distinct heads for nominal notes, attacks and keyboard tones."""

import hashlib
from io import BytesIO

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.singing import FRAMES, HOP, PITCH_MAX, PITCH_MIN, RATE
from experiments.singing.network import WIDTH, Singer, features

KEYS = PITCH_MAX - PITCH_MIN + 1
VERSION = "inverse-orchestra/lied-1"


def spectra(wave):
    # A long window resolves stationary piano partials. A short one preserves attacks.
    x = wave.float() / wave.abs().amax(1, keepdim=True).clamp(min=1e-6)
    p = torch.arange(PITCH_MIN, PITCH_MAX + 1, device=wave.device)
    partials = torch.arange(1, 9, device=wave.device)[:, None]
    bins = partials * 440 * torch.exp2((p[None] - 69) / 12) * (4096 / RATE)
    at = bins.long().clamp(max=2047)
    frac = (bins - at).clamp(0, 1)
    result = []
    for width in (4096, 1024):
        window = torch.hann_window(width, device=x.device)
        mag = torch.stft(
            x, 4096, HOP, width, window, pad_mode="constant", return_complex=True
        ).abs()[:, :, :FRAMES]
        power = mag.norm(dim=1, keepdim=True)
        mag = mag / (power.clamp(min=0.1) + 0.15 * power.mean(2, keepdim=True))
        amp = (1 - frac[:, :, None]) * mag[:, at] + frac[:, :, None] * mag[:, at + 1]
        result.append(torch.log1p(100 * amp) * (bins[None, :, :, None] < 1940))
    bright = result[1]
    result.append(bright - F.pad(bright[:, :, :, :-1], (1, 0)))
    return torch.cat(result, 1)


class Context(nn.Module):
    def __init__(self, width, pitch, time):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                width, width, 3, padding=(pitch, time), dilation=(pitch, time), groups=4, bias=False
            ),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


class Reader(nn.Module):
    """Distinguish aligned vocal and piano events using octave and harmonic context."""

    def __init__(self, base=None):
        super().__init__()
        self.stem = Singer() if base is None else base
        width = 48
        self.joint = nn.Sequential(
            nn.Conv2d(WIDTH + 24, width, 1, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            *(Context(width, p, t) for p, t in [(1, 1), (3, 2), (4, 3), (7, 5), (12, 9), (1, 1)]),
        )
        self.pooled = nn.Sequential(
            nn.Conv1d(2 * width, width, 5, padding=2), nn.SiLU(), nn.Conv1d(width, 2, 1)
        )
        self.events = nn.Conv2d(width, 3, 1)

    def forward(self, wave):
        x = features(wave)
        h = self.stem.local(x)
        null = self.stem.silent(torch.cat([h.mean(2), h.amax(2)], 1))
        active = h[:, :, ::2]
        voice = self.stem.voiced(active).squeeze(1)
        z = self.joint(
            torch.cat((active, spectra(wave)), 1).contiguous(memory_format=torch.channels_last)
        )
        silence = self.pooled(torch.cat((z.mean(2), z.amax(2)), 1))
        adjust, attacks, keyboard = self.events(z).unbind(dim=1)
        return (
            torch.cat([null + silence[:, :1], voice + adjust], 1),
            torch.cat([silence[:, 1:2], attacks], 1),
            keyboard,
        )


def save(model, path):
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            version=VERSION,
            **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
        )


def load(path, digest, device):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unverified model at {path}")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if str(data["version"]) != VERSION:
            raise ValueError("Incompatible model")
        tensors = {k: torch.from_numpy(data[k]) for k in data.files if k != "version"}
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Nonfinite parameters")
    net = Reader()
    net.load_state_dict(tensors, strict=True)
    return net.to(device, memory_format=torch.channels_last).eval()
