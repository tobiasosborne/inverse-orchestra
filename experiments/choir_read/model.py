"""One shared spectrum reader with four lines, an unordered set and a voice count."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.lied.network import KEYS, Context, spectra
from experiments.singing import PITCH_MIN
from experiments.singing.network import features

from . import VERSION

WIDTH = 48
CHANNELS = 56
POSITIVE = 4.0


def observe(audio):
    """Use only the pitch-time harmonic analysis, never an old vocal classifier."""
    return torch.cat((features(audio)[:, :, ::2], spectra(audio)), 1)


class Choir(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(CHANNELS, WIDTH, 3, padding=1, bias=False),
            nn.BatchNorm2d(WIDTH),
            nn.SiLU(),
            *(
                Context(WIDTH, p, t)
                for p, t in [(1, 1), (1, 2), (2, 3), (7, 5), (12, 9), (1, 4), (1, 1)]
            ),
        )
        self.tones = nn.Conv2d(WIDTH, 5, 1)
        self.pooled = nn.Sequential(
            nn.Conv1d(WIDTH * 2, WIDTH, 7, padding=3), nn.SiLU(), nn.Conv1d(WIDTH, 9, 1)
        )
        keys = torch.arange(KEYS) + PITCH_MIN
        mid = torch.tensor([70.0, 63.0, 56.0, 48.0])[:, None]
        self.register_buffer("prior", -0.5 * ((keys[None] - mid) / 7.0) ** 2)

    def forward(self, x):
        z = self.local(x)
        null = self.pooled(torch.cat([z.mean(2), z.amax(2)], 1))
        pitches = self.tones(z)
        role = pitches[:, :4] + self.prior[None, :, :, None]
        return torch.cat([null[:, :4, None], role], 2), pitches[:, 4], null[:, 4:]


def labels(pitch):
    """Zero means a rest, -1 means uncertain. Unknown lines never imply a negative."""
    key = (pitch.round().long() - PITCH_MIN + 1).clamp(1, KEYS)
    known = (pitch >= 0) & ((pitch == 0) | ((pitch >= PITCH_MIN) & (pitch < PITCH_MIN + KEYS)))
    ids = torch.where(known, torch.where(pitch > 0, key, 0), -100)
    total = (ids > 0).sum(1)
    complete = known.all(1)
    active = F.one_hot(ids.clamp(min=0), KEYS + 1).amax(1)[:, :, 1:].transpose(1, 2).float()
    return ids, active, torch.where(complete, total, -100)


def loss(outputs, truth):
    channels, tones, number = outputs
    ids, active, total = truth
    voice = F.cross_entropy(channels.transpose(1, 2).float(), ids, reduction="none")
    voice = voice.sum() / (ids >= 0).sum().clamp(min=1)
    count = F.cross_entropy(number.float(), total, reduction="none")
    count = count.sum() / (total >= 0).sum().clamp(min=1)
    raw = F.binary_cross_entropy_with_logits(tones.float(), active, reduction="none")
    weights = (1 + (POSITIVE - 1) * active) * ((total[:, None] >= 0) | (active > 0))
    key = (weights * raw).sum() / weights.sum().clamp(min=1)
    return voice + 2.25 * key + 0.22 * count


def posterior(outputs):
    channels, tones, number = outputs
    return (
        channels.float().softmax(2),
        (tones.float() - np.log(POSITIVE)).sigmoid(),
        number.float().softmax(1),
    )


def save(model, path):
    with path.open("xb") as file:
        np.savez_compressed(
            file,
            version=VERSION,
            **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
        )


def load(path, digest, device="cpu"):
    file = Path(path).read_bytes()
    if sha256(file).hexdigest() != digest:
        raise ValueError("Unverified choir weights")
    with np.load(BytesIO(file), allow_pickle=False) as data:
        if str(data["version"]) != VERSION:
            raise ValueError("Unsupported choir model")
        tensors = {k: torch.from_numpy(data[k]) for k in data if k != "version"}
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise ValueError("Nonfinite parameters")
    model = Choir()
    model.load_state_dict(tensors, strict=True)
    return model.eval().to(device, memory_format=torch.channels_last)
