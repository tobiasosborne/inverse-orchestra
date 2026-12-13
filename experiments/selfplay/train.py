"""Fit section probabilities to synthetic proposal labels, saving portable float arrays."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .head import design


def fit(rows, columns, *, epochs=18, seeds=(91, 92, 93)):
    x = np.vstack([design(r["features"], columns) for r in rows])
    y = torch.from_numpy(np.vstack([r["labels"] for r in rows]))
    center = x.mean(0)
    scale = x.std(0).clip(min=0.008)
    x = torch.from_numpy(((x - center) / scale).clip(-4, 4))
    weights = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Linear(x.shape[1], 112),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(112, 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, y.shape[1]),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.008)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0004)
        for _ in range(epochs):
            model.train()
            for ix in torch.randperm(len(x)).split(128):
                opt.zero_grad(set_to_none=True)
                pred = model(x[ix])
                loss = F.binary_cross_entropy_with_logits(pred, y[ix], reduction="sum") / len(ix)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
            schedule.step()
        weights.append([v.detach().numpy().T.copy() for v in model.parameters()])
    packed = {
        key: np.stack(col)
        for key, col in zip(
            ("w1", "b1", "w2", "b2", "w3", "b3"), zip(*weights, strict=True), strict=True
        )
    }
    return {"mean": center, "scale": scale, **packed}
