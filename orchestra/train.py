"""Fit an independent set of compact, regularized classifiers on BSED 01–10."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from .corpus import material, reference
from .evidence import features
from .parts import NTRAIN


def targets(m, ref):
    # A reference event votes for at most one candidate. Different instruments
    # can vote for the same candidate, including divisi and unisons.
    y = np.zeros((len(m), 1 + NTRAIN), np.float32)
    for a, b, p, k in ref:
        ids = np.flatnonzero((m[:, 2] == p) & (np.abs(m[:, 0] - a) <= 0.1))
        if not len(ids):
            continue
        i = ids[np.argmin(abs(m[ids, 0] - a) - 0.028 * m[ids, 4])]
        y[i, 0] = 1
        y[i, 1 + int(k)] = 1
    return y


def train():
    rows = []
    for path in material("train"):
        with np.load(path) as a:
            d = dict(a)
        ref, _ = reference(path)
        rows.append((features(d)[0], targets(d["meta"], ref)))
    weights = fit(rows)
    Path("weights").mkdir(exist_ok=True)
    np.savez_compressed("weights/sections.npz", **weights)


def fit(rows):
    """Fit the same six classifiers with a choice of input features."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    x, y = [np.concatenate(z) for z in zip(*rows)]
    print("examples", x.shape, "matched", y.sum(0))
    mean, scale = x.mean(0), x.std(0).clip(0.036)
    X = torch.tensor(np.clip((x - mean) / scale, -4.0, 4.0))
    Y = torch.tensor(y)
    states = []
    for seed in range(6):
        torch.manual_seed(661 + seed)
        net = nn.Sequential(
            nn.Dropout(0.18),
            nn.Linear(X.shape[1], 96),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(96, Y.shape[1]),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.08)
        for epoch in range(15):
            for ids in torch.randperm(len(X)).split(384):
                r = net(X[ids])
                z = Y[ids]
                active = z[:, 0] > 0
                loss = bce(r[:, 0], z[:, 0]) + 4 * bce(r[active, 1:], z[active, 1:])
                opt.zero_grad()
                loss.backward()
                opt.step()
        states.append([v.detach().numpy().T for v in net.parameters()])
    model = {k: np.stack(a) for k, a in zip(["w1", "b1", "w2", "b2"], zip(*states))}
    print("ensemble parameters", sum(a.size for a in model.values()))
    return {"mean": mean, "scale": scale, **model}


if __name__ == "__main__":
    train()
