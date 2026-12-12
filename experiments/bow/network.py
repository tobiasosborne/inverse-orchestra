"""A conditional violin spectral envelope, with a distribution over performed controls."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .analysis import BANDS, H, hz


def inputs(controls):
    """Frame controls, expressed relative to this note and the player's typical level."""
    p, age, left, bend, level = np.asarray(controls, float).T
    duration = age + left
    position = age / np.maximum(duration, 0.02)
    actual = p + bend / 100
    angle = (
        actual[:, None] * 2 * np.pi / np.array([0.78, 1.3, 1.9, 2.7, 3.8, 5.5, 8, 12, 17, 26, 38])
    )
    at = np.exp(-age[:, None] / np.array([0.026, 0.080, 0.21]))
    tail = np.exp(-left[:, None] / np.array([0.026, 0.080, 0.21]))
    # Nearby frequencies can lie on different sides of a body resonance.
    anchor = np.exp(-0.5 * ((actual[:, None] - np.arange(53, 98)) / 0.74) ** 2)
    return np.column_stack(
        [
            (p - 73) / 10,
            bend / 46,
            level.clip(-26, 12) / 9,
            position,
            np.log(duration.clip(0.06, 3)),
            at,
            tail,
            np.sin(angle),
            np.cos(angle),
            anchor,
        ]
    ).astype(np.float32)


class Envelope(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(78, 160),
            nn.SiLU(),
            nn.Linear(160, 192),
            nn.SiLU(),
            nn.Linear(192, 160),
            nn.SiLU(),
            nn.Linear(160, 49),
        )

    def forward(self, x):
        z = self.net(x)
        return torch.cat([z[:, :40] * 12 - 28, z[:, 40:] * 10 - 44], dim=1)


def losses(db, labels, mask):
    target_db = 20 * torch.log10(labels.clamp_min(0.00032))
    smooth = F.smooth_l1_loss(db, target_db, beta=5, reduction="none")
    log = (smooth * mask).sum(1) / mask.sum(1)
    actual = F.normalize(labels[:, :40] * mask[:, :40], dim=1)
    projected = F.normalize(torch.pow(10.0, db[:, :40].clamp(-75, 5) / 20) * mask[:, :40], dim=1)
    linear = ((actual - projected) ** 2).sum(1)
    return log + 13 * linear


def predict(net, controls):
    data = inputs(controls)
    with torch.inference_mode():
        levels = net(torch.from_numpy(data).to(next(net.parameters()).device)).cpu().numpy()
    p = hz(controls[:, 0] + controls[:, 3] / 100)
    amps = 10 ** (levels.clip(-74, 3) / 20)
    partials = amps[:, : len(H)] * np.clip((19200.0 - p[:, None] * H) / 1550, 0, 1)
    tone = partials / np.maximum(np.linalg.norm(partials, axis=1, keepdims=True), 1e-8)
    return tone, amps[:, -(len(BANDS) - 1) :]


def samples(data):
    controls = data[:, 1:6]
    active = hz(controls[:, 0] + controls[:, 3] / 100)[:, None] * H < 18700
    mask = np.column_stack([active, np.ones((len(active), len(BANDS) - 1))]).astype(np.float32)
    return inputs(controls), data[:, 7:].astype(np.float32), mask
