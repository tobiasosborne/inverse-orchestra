"""Portable binary forests. Prediction reads data arrays only."""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Forest:
    roots: np.ndarray
    children: np.ndarray
    feature: np.ndarray
    threshold: np.ndarray
    value: np.ndarray

    def predict(self, x):
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite bass measurements")
        # Trees have at most 17 levels. Terminals point back to themselves.
        p = np.empty(len(x))
        for first in range(0, len(x), 1024):
            chunk = x[first : first + 1024]
            idx = np.broadcast_to(self.roots, (len(chunk), len(self.roots)))
            rows = np.arange(len(chunk))[:, None]
            for _ in range(17):
                right = chunk[rows, self.feature[idx]] > self.threshold[idx]
                idx = self.children[idx, right.astype(int)]
            p[first : first + len(chunk)] = self.value[idx].mean(axis=1)
        return p


def matrix(d, wave, variant):
    pieces = [d.direct, d.context]
    if variant != "direct":
        pieces.append(d.octave)
    if variant != "standalone":
        pieces.append(d.detector)
    if variant != "detector":
        pieces.append(wave)
    return np.column_stack(pieces).astype(np.float32)


def load(path, digest):
    """Load a verified local model produced by scripts.foundation_fit."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Changed low-string model")
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if str(data["format"]) != "foundation/1":
            raise ValueError("Unsupported low-string model")
        return {
            str(variant): tuple(
                Forest(**{key: data[f"{variant}.{k}.{key}"] for key in Forest.__annotations__})
                for k in (0, 1)
            )
            for variant in data["variants"]
        }
