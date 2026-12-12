"""Section-conditioned inference with sparse, directed musical context."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn.functional import silu

from orchestra.parts import NTRAIN

from .trees import eligible


def links(o, physical):
    """Select neighbors by timing and voice-leading. No absolute-time features."""
    t, end, p = o.meta[:, :3].T
    n = len(p)
    _, j = cKDTree(t[:, None]).query(t[:, None], k=min(n, 64))
    j = j.reshape(n, -1)
    dt = t[j] - t[:, None]
    dp = abs(p[j] - p[:, None])
    gap = np.where(dt >= 0, t[j] - end[:, None], t[:, None] - end[j])
    # Similar timbre, channel balance and spectral width can support the
    # continuation of a line even on the opposite side of a chord.
    cosine = np.einsum("nd,nsd->ns", o.hidden[:, :32], o.hidden[j, :32]).clip(-1, 1)
    timbre = np.exp(2.5 * (cosine - 1))
    if physical:
        space = o.body[:, [6, 8, 9, 10, 11, 12]]
        difference = ((space[:, None, :] - space[j]) ** 2).sum(axis=2)
        timbre *= np.exp(-2 * difference)
    far = (abs(dt) > 0.065) * (abs(dt) < 2.5)
    line = far * np.exp(-abs(gap) * 4.5 - abs(dt) * 0.8 - dp / 6.5)
    chord = (dp > 0) * np.exp(-0.5 * (dt / 0.055) ** 2)
    same = far * (dp == 0) * np.exp(-abs(dt))
    similar = far * np.exp(-dp / 8 - abs(dt) / 1.4) * timbre
    affinity = np.stack([line * (dt < 0), line * (dt > 0), chord, same, similar], axis=1)
    affinity *= np.clip(o.support[j, None], 0.025, 1).transpose(0, 2, 1)
    g = affinity.max(axis=1)
    selected = np.argpartition(-g, min(15, g.shape[1] - 1), axis=1)[:, :16]
    affinity = np.take_along_axis(affinity, selected[:, None, :], axis=2)
    neighbors = np.take_along_axis(j, selected, axis=1)
    affinity /= 0.12 + affinity.sum(axis=2, keepdims=True)
    return neighbors, affinity.astype(np.float32)


@dataclass(frozen=True)
class Input:
    global_x: np.ndarray
    cells: np.ndarray
    prior: np.ndarray
    mask: np.ndarray
    neighbors: np.ndarray
    affinity: np.ndarray


def encode(o, physical):
    neighbors, affinity = links(o, physical)
    pitch = o.meta[:, 2, None]
    register = np.exp(-0.5 * ((pitch - np.arange(24, 104, 4)) / 5) ** 2)
    body = o.body if physical else np.zeros_like(o.body)
    section = o.section if physical else np.zeros_like(o.section)
    x = np.column_stack([o.local, o.hidden, body, register])
    label = np.broadcast_to(np.eye(NTRAIN), (len(x), NTRAIN, NTRAIN))
    cells = np.concatenate([o.base, o.motion, section, label], axis=2)
    q = np.clip(o.prior[:, :NTRAIN] * o.support[:, None], 0.003, 0.997)
    return Input(
        x.astype(np.float32),
        cells.astype(np.float32),
        np.log(q / (1 - q)).astype(np.float32),
        eligible(o.meta),
        neighbors,
        affinity,
    )


def normalize(items):
    def stats(x):
        return x.mean(axis=0), x.std(axis=0).clip(min=0.025)

    a, b = stats(np.concatenate([v.global_x for v in items]))
    c, d = stats(np.concatenate([v.cells[v.mask] for v in items]))
    return {"a": a, "b": b, "c": c, "d": d}


def tensors(v, stats):
    x = np.clip((v.global_x - stats["a"]) / stats["b"], -4, 4)
    z = np.clip((v.cells - stats["c"]) / stats["d"], -4, 4)
    return tuple(torch.from_numpy(a) for a in (x, z, v.prior, v.mask, v.neighbors, v.affinity))


class Listener(nn.Module):
    """Share evidence across sections, then exchange activity on five directed graphs."""

    def __init__(self, width, features):
        super().__init__()
        self.global_state = nn.Sequential(
            nn.Dropout(0.24), nn.Linear(width, 72), nn.SiLU(), nn.Dropout(0.24)
        )
        self.presence = nn.Linear(72, 1)
        self.individual = nn.Linear(72, NTRAIN)
        self.sound = nn.Linear(72, 48)
        self.cell = nn.Sequential(nn.Dropout(0.12), nn.Linear(features, 48))
        self.read = nn.Sequential(nn.Dropout(0.23), nn.Linear(48, 1))
        self.context = nn.Sequential(
            nn.Linear(48 + 5 + 3, 28), nn.SiLU(), nn.Dropout(0.20), nn.Linear(28, 2)
        )

    def forward(self, x, z, prior, mask, j, affinity):
        # The pitch-level and section-level heads are trained together.
        h = self.global_state(x)
        attack = self.presence(h).squeeze(1)
        direct = self.individual(h)
        code = silu(self.cell(z) + self.sound(h)[:, None, :])
        vote = 0.58 * prior + self.read(code).squeeze(2) + 0.32 * direct
        activity = torch.sigmoid(vote) * mask
        summary = affinity @ activity[j]
        max_vote = activity.amax(dim=1, keepdim=True)
        counts = activity.sum(dim=1, keepdim=True)
        update = torch.cat(
            [
                code,
                summary.transpose(1, 2),
                torch.stack(
                    [activity, max_vote.expand_as(activity), counts.expand_as(activity)], dim=2
                ),
            ],
            dim=2,
        )
        correction = self.context(update)
        return vote + correction[:, :, 0], correction[:, :, 1], attack, vote


def states(weights):
    stats = {k: weights[k] for k in ("a", "b", "c", "d")}
    nets = []
    for i in range(len(weights["presence.bias"])):
        net = Listener(len(stats["a"]), len(stats["c"]))
        net.load_state_dict({k: torch.from_numpy(weights[k][i]) for k in net.state_dict()})
        nets.append(net.eval())
    return stats, nets


@torch.inference_mode()
def probabilities(o, model, *, physical=True):
    stats, nets = model
    inputs = tensors(encode(o, physical), stats)
    out = []
    for net in nets:
        vote, second, attack, _ = net(*inputs)
        score = torch.sigmoid(vote) * inputs[3]
        out.append(
            torch.stack(
                [
                    score,
                    score * torch.sigmoid(second),
                    torch.sigmoid(attack[:, None]).expand_as(score),
                ],
                dim=2,
            )
        )
    return torch.stack(out).mean(0).numpy()
