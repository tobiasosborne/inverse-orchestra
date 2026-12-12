"""Small instrument classifiers on a shared frozen representation."""

import numpy as np
from scipy.special import softmax

from .exercises import SECTIONS

METHODS = ("recorded", "synthetic", "mixed")


def features(pitch, prob, embedding, hidden):
    """Use the unshifted pass. The original source labels are never inputs."""
    delta = (np.asarray(pitch)[:, None] - np.arange(24, 105, 4)) / 6.0
    return np.column_stack(
        [np.exp(-0.5 * delta**2), np.sqrt(np.maximum(0.0, prob)), embedding, hidden]
    ).astype(float)


def design(d):
    return features(d["notes"][:, 2], d["votes"][:, 0], d["emb"][:, 0], d["hidden"])


def predict(x, weights):
    if (
        weights.shape != (len(SECTIONS), x.shape[1] + 1)
        or not np.isfinite(weights).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid portfolio readout")
    return softmax(x @ weights[:, 1:].T + weights[:, 0], axis=1)
