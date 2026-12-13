"""Blend eight-second receptive fields without passing file identity or labels."""

import numpy as np
import torch

from experiments.singing import FRAMES, HOP, SAMPLES

from .network import KEYS


@torch.no_grad()
def posterior(models, x, count, device, batch=10):
    starts = np.arange(0, max(0, count - FRAMES) + 1, FRAMES // 2)
    if starts[-1] + FRAMES < count:
        starts = np.r_[starts, count - FRAMES]
    signal = np.pad(x, (0, max(0, SAMPLES + starts[-1] * HOP - len(x))))
    values = np.zeros((1 + 3 * KEYS, count), np.float32)
    if not np.any(x):
        values[0] = 1.0
        return values
    weight = np.zeros(count, np.float32)
    ramp = np.minimum(1, (np.minimum(np.arange(FRAMES) + 1, np.arange(FRAMES, 0, -1)) / 50) ** 2)
    for i in range(0, len(starts), batch):
        offsets = starts[i : i + batch]
        windows = np.stack([signal[t * HOP : t * HOP + SAMPLES] for t in offsets])
        wave = torch.from_numpy(windows).to(device)
        sums = 0.0
        for model in models:
            logits, attacks, piano = model(wave)
            sums = sums + torch.cat(
                [
                    logits.float().softmax(1),
                    attacks.float().softmax(1)[:, 1:],
                    piano.float().sigmoid(),
                ],
                1,
            )
        estimates = (sums / len(models)).cpu().numpy()
        for start, row in zip(offsets, estimates, strict=True):
            end = min(start + FRAMES, count)
            span = end - start
            values[:, start:end] += ramp[:span] * row[:, :span]
            weight[start:end] += ramp[:span]
    return np.clip(values / weight, 0, 1)
