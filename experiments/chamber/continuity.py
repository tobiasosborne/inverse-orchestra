"""Portable link and note scores. No piece, player or instrument label enters a feature."""

from dataclasses import dataclass

import numpy as np

from experiments.resonance.observe import unit

HISTORY = 20


def pairs(n):
    rows = np.arange(n)[:, None]
    return np.nonzero(rows > np.arange(HISTORY))


def links(d):
    """Features for the chance that this is a player's next attack."""
    t, b, p = d["notes"].T
    i, lag = pairs(len(t))
    j = i - lag - 1
    gap = t[i] - b[j]
    dt = t[i] - t[j]
    lead = b[j] - t[j]
    now = b[i] - t[i]
    dp = abs(p[i] - p[j])
    ratio = abs(np.log(lead / now))
    x = [
        np.log(dt + 0.04),
        dp,
        np.log(dp + 1),
        (dp == 0),
        (dp == 12),
        np.log(1 + lag),
        ratio,
        gap.clip(-0.15, 0.20),
        np.maximum(gap, 0).clip(0, 1.5),
        np.maximum(-gap, 0).clip(0, 0.35),
        (dt < 0.052),
        (dt < 0.093),
        (gap < -0.032),
        (gap < -0.07),
        np.minimum(1, np.maximum(0, -gap) / np.minimum(lead, now)),
        np.exp(-abs(gap + 0.005) / 0.036),
        np.exp(-abs(gap) / 0.145),
        abs(np.log((now + 0.02) / (dt + 0.02))),
    ]
    for z in [
        d["hidden"],
        d["emb"][:, 0],
        d["emb"].sum(axis=1),
        d["votes"].sum(axis=1),
        np.sqrt(np.maximum(0, d["votes"].sum(axis=1))),
        d["local"][:, 48:68],
        d["local"][:, 68:88],
        d["local"][:, 88:],
        d["shape"],
    ]:
        a = unit(z.astype(float))
        score = np.sum(a[i] * a[j], axis=1).clip(-1, 1)
        x.extend((score, np.sqrt(1 - score), score * np.exp(-dp / 5)))
    return np.column_stack(x)


def presence(d):
    """Reliability at the fixed pitch and onset, independent of desk assignment."""
    notes = d["notes"]
    t, b, p = notes.T
    stat = d["stats"]
    overlap = d["observed"]
    count = np.maximum(1, overlap.sum(1))
    mean = stat.sum(axis=1) / count[:, None]
    q = d["local"]
    active = d["votes"].sum(1) / count[:, None]
    return np.column_stack(
        [
            np.log(b - t + 0.01),
            p / 12,
            d["meta"][:, 4:],
            d["shape"],
            stat[:, 0, 3],
            mean[:, 2:],
            count,
            abs(stat[:, :, :2]).max(axis=1),
            np.log(0.001 + (1 - mean[:, 3]).clip(0)),
            q[:, :6],
            q[:, 24:28],
            active.max(1),
            np.linalg.norm(active, axis=1),
            d["local_sections"][:, :, 9].max(axis=1),
            np.linalg.norm(d["emb"].sum(1), axis=1) / count,
        ]
    )


@dataclass(frozen=True)
class Linear:
    weights: tuple[float, ...]
    bias: float

    def apply(self, x):
        if x.ndim != 2 or len(self.weights) != x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Invalid line features")
        return x @ self.weights + self.bias


def link_table(d, model):
    n = len(d["notes"])
    scores = np.zeros((n, HISTORY))
    scores[pairs(n)] = model.apply(links(d))
    return scores
