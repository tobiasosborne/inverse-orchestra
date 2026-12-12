"""One convolutional onset model for both representations of the instrument."""

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d
from torch import nn

from .evidence import FPS, KEYS, LAGS, PARTIALS


def layer(n, width, kernel=(3, 3), dilation=(1, 1)):
    pad = tuple((k // 2) * d for k, d in zip(kernel, dilation, strict=True))
    return nn.Sequential(
        nn.Conv2d(n, width, kernel, padding=pad, dilation=dilation, bias=False),
        nn.BatchNorm2d(width),
        nn.SiLU(),
    )


class Hammer(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.register_buffer("key", torch.linspace(-1, 1, len(KEYS))[None, None, None, :])
        self.entry = layer(PARTIALS * (1 + len(LAGS)) + 1, width)
        self.body = nn.ModuleList(
            [
                nn.Sequential(layer(width, width, dilation=(1, 1)), layer(width, width, (3, 1))),
                nn.Sequential(layer(width, width, dilation=(2, 12)), layer(width, width, (3, 1))),
                nn.Sequential(layer(width, width, dilation=(3, 1)), layer(width, width, (3, 1))),
            ]
        )
        self.final = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        key = self.key.expand(len(x), 1, x.shape[2], -1)
        h = self.entry(torch.cat([x, key], 1))
        for block in self.body:
            h = h + block(h)
        return self.final(h).squeeze(1)


def labels(n, notes):
    target = np.zeros((n, len(KEYS)), np.float32)
    for start, _, pitch, _ in notes:
        center = round(start * FPS)
        for t in range(max(0, center - 1), min(n, center + 2)):
            target[t, int(pitch) - KEYS[0]] = 1
    return target


def detect(prob, threshold):
    """Suppress nearby duplicates on one key. No estimate of key-up is made here."""
    if prob.ndim != 2 or prob.shape[1] != len(KEYS) or not np.isfinite(prob).all():
        raise ValueError("Invalid activation map")
    peaks = maximum_filter1d(prob, size=7, axis=0, mode="constant")
    t, p = np.nonzero((prob >= threshold) & (prob == peaks))
    if not len(t):
        return np.empty((0, 3))
    keep = np.ones(len(t), bool)
    last = np.full(len(KEYS), -10)
    for i, (frame, key) in enumerate(zip(t, p, strict=True)):
        if frame - last[key] <= 3:
            keep[i] = False
        else:
            last[key] = frame
    return np.column_stack((t[keep] / FPS, KEYS[p[keep]], prob[t[keep], p[keep]]))


def note_array(hits):
    """Placeholders for attack-only evaluation with the four-column duet matcher."""
    a, p, _ = hits.T
    return np.column_stack((a, a + 0.05, p, np.zeros(len(a))))
