"""Frame-level singing melody from pressure spectra sampled along harmonic series."""

import hashlib
from io import BytesIO

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import BINS, FRAMES, HOP, PITCH_MIN, RATE, SAMPLES, STEPS

VERSION = "inverse-orchestra/singing-1"
PARTIALS = 10
FFT = 4096
WIDTH = 32
NCHANNEL = PARTIALS * 3 + 2


def features(wave):
    """Amplitude, contrast and partial drift at each candidate fundamental.

    A row sees a log-frequency comb and both of its shoulders. A held violin
    and a singer can have the same energy and differ in how those combs move.
    """
    if wave.ndim != 2 or wave.shape[1] != SAMPLES or not wave.is_floating_point():
        raise ValueError("Expected fixed-length floating point mixtures")
    device = wave.device
    x = wave.float()
    peak = x.abs().amax(dim=1, keepdim=True)
    x = x / peak.clamp(min=1.0e-6)
    window = torch.hann_window(2048, device=device)
    spectrum = torch.stft(
        x, FFT, HOP, window.numel(), window, center=True, pad_mode="constant", return_complex=True
    ).abs()[:, :, :FRAMES]
    power = spectrum.square().sum(dim=1, keepdim=True).sqrt()
    reference = power.clamp(min=0.1) + 0.08 * power.mean(dim=2, keepdim=True)
    # A half-semitone grid with 1.5-semitone margins for local contrast.
    pitch = torch.arange(-3, BINS + 3, device=device) / STEPS + PITCH_MIN
    hz = 440.0 * torch.exp2((pitch - 69.0) / 12.0)
    harmonic = torch.arange(1, PARTIALS + 1, device=device)
    hz = harmonic[:, None] * hz
    bins = hz * (FFT / RATE)
    at = bins.long().clamp(max=FFT // 2 - 1)
    frac = (bins - at).clamp(0, 1)
    s = spectrum / reference
    magnitude = (1 - frac[:, :, None]) * s[:, at] + frac[:, :, None] * s[:, at + 1]
    bank = torch.log1p(90.0 * magnitude) * (hz[None, :, :, None] < 0.465 * RATE)
    center = bank[:, :, 3:-3]
    contrast = center - 0.5 * (bank[:, :, :-6] + bank[:, :, 6:])
    slope = bank[:, :, 4:-2] - bank[:, :, 2:-4]
    broad = torch.log1p(power) / 6
    broad = broad[:, :, None, :].expand(-1, -1, BINS, -1)
    axis = ((pitch[3:-3] - 60.0) / 24.0)[None, None, :, None].expand(len(x), 1, -1, FRAMES)
    return torch.cat((center, contrast, slope, broad, axis), dim=1)


class Context(nn.Module):
    """Residual pitch-time neighborhood, with dilation in time alone."""

    def __init__(self, dilation):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(
                WIDTH, WIDTH, 3, padding=(1, dilation), dilation=(1, dilation), groups=4, bias=False
            ),
            nn.BatchNorm2d(WIDTH),
            nn.SiLU(),
            nn.Conv2d(WIDTH, WIDTH, 1, bias=False),
            nn.BatchNorm2d(WIDTH),
        )

    def forward(self, x):
        return F.silu(x + self.branch(x))


class Singer(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(NCHANNEL, WIDTH, 3, padding=1, bias=False),
            nn.BatchNorm2d(WIDTH),
            nn.SiLU(),
            *(Context(d) for d in (1, 2, 4, 8, 16, 2)),
        )
        self.voiced = nn.Conv2d(WIDTH, 1, 1)
        self.silent = nn.Sequential(
            nn.Conv1d(2 * WIDTH, WIDTH, 5, padding=2), nn.SiLU(), nn.Conv1d(WIDTH, 1, 1)
        )

    def forward(self, x):
        y = self.local(x)
        null = self.silent(torch.cat([y.mean(2), y.amax(2)], 1))
        logits = self.voiced(y).squeeze(1)
        return torch.cat((null, logits), dim=1)


def labels(pitch):
    """Zero denotes silence, negative values missing supervision."""
    ids = (1 + torch.round((pitch - PITCH_MIN) * STEPS).long()).clamp(1, BINS)
    return torch.where(pitch > 0, ids, torch.where(pitch == 0, 0, -100))


def probabilities(logits):
    p = logits.float().softmax(dim=1)
    return 1 - p[:, 0], p[:, 1:]


def save(model, path, threshold):
    state = {name: p.detach().cpu().numpy() for name, p in model.state_dict().items()}
    with path.open("xb") as f:
        np.savez_compressed(f, version=VERSION, threshold=threshold, **state)


def load(path, digest, device="cpu"):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unverified singing model")
    model = Singer()
    with np.load(BytesIO(data), allow_pickle=False) as data:
        if str(data["version"]) != VERSION:
            raise ValueError("Different voice model version")
        values = {
            k: torch.from_numpy(data[k]) for k in data.files if k not in ("version", "threshold")
        }
        if any(not torch.isfinite(v).all() for v in values.values()):
            raise ValueError("Invalid voice model values")
        threshold = float(data["threshold"])
        if not 0 < threshold < 1:
            raise ValueError("Invalid voice threshold")
    model.load_state_dict(values, strict=True)
    return model.eval().to(device, memory_format=torch.channels_last), threshold
