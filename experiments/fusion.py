"""One real-label readout, identical architecture, seed and schedule per comparison."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from orchestra.corpus import material, reference
from orchestra.evidence import blend, features, predict
from orchestra.train import fit, targets

from .bounds import CACHE
from .simulator import BASES

VARIANTS = [
    "control",
    "one",
    "two",
    "noise",
    "room",
    "other",
    "self",
    "stereo",
    "context",
    "combined",
]
SYNTH = BASES + ["other", "self"]
NAMES = [
    "flute",
    "oboe",
    "clarinet",
    "bassoon",
    "french_horn",
    "trumpet",
    "trombone",
    "timpani",
    "violin",
    "viola",
    "cello",
    "double_bass",
]


def local_memory(d, f):
    """Leave-one-attack-out soft exemplars with no access to real section labels."""
    t, _, p = d["meta"][:, :3].T
    # Link similar notes up to 12 seconds apart, ignoring near-simultaneous notes.
    # Limit to 72 neighbors for both time and memory at concert scale.
    x = np.column_stack([t / 5, p / 7, d["emb"] * 2])
    _, j = cKDTree(x).query(x, k=min(73, len(t)))
    j = np.asarray(j).reshape(len(t), -1)
    dt = abs(t[:, None] - t[j])
    dp = abs(p[:, None] - p[j])
    names = d["instruments"].tolist()
    q = d["prob"][:, [names.index(n) for n in NAMES]]
    m = f["stereo"][:, :5]
    se = np.sum((m[:, None] - m[j]) ** 2, axis=2)
    cos = np.einsum("ic,ijc->ij", d["emb"], d["emb"][j])
    reliable = np.maximum(d["repair"], d["meta"][:, 4])
    weight = (
        np.exp(5 * (cos - 1) - dp / 9 - dt / 7 - se * 2)
        * (dt > 0.2)
        * (dt <= 12)
        * reliable[j] ** 2
    )
    return np.einsum("ij,ijk->ik", weight, q[j]) / (0.2 + weight.sum(1, keepdims=True))


def extras(d, f, name):
    out = np.zeros((len(d["meta"]), 64), np.float32)
    if name in SYNTH:
        out[:, :12] = np.sqrt(f[name])
    if name == "combined":
        out[:, :12] = np.sqrt(f["self"])
    if name in ("stereo", "combined"):
        out[:, 12:52] = f["stereo"]
    if name in ("context", "combined"):
        out[:, 52:] = np.sqrt(local_memory(d, f))
    return out


def train(name):
    rows = []
    for path in material("train"):
        d = dict(np.load(path))
        f = dict(np.load(CACHE / "probes" / path.name))
        x, _ = features(d)
        rows.append(
            (np.column_stack([x, extras(d, f, name)]), targets(d["meta"], reference(path)[0]))
        )
    print(name, flush=True)
    wt = fit(rows)
    np.savez_compressed(CACHE / f"head-{name}.npz", **wt)


def scores(d, probe, head, name, base=None):
    raw, graph = features(d) if base is None else base
    x = raw if name == "original" else np.column_stack([raw, extras(d, probe, name)])
    return blend(d, predict(head, x), graph)


def load(name):
    return dict(
        np.load(Path("weights/sections.npz") if name == "original" else CACHE / f"head-{name}.npz")
    )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or VARIANTS:
        train(name)
