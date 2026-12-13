"""Write note lengths in an existing score, retaining each attack, desk and onset."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.values import _write
from symphony.score import PPQ, Score

from .acoustic import SAMPLES, STEP, measure, scale
from .values import acoustic, options

FORMAT = "inverse-orchestra/gatescore-1"
RULES = {
    "simple": 1.4,
    "dotted": 0.55,
    "triplet": 0.6,
    "aligned": 0.4,
    "beat": 0.2,
    "bar": 0.4,
    "contact_error": -2.0,
    "overrun": -0.5,
    "touch": 0.4,
    "original": 1.0,
    "parallel": 0.25,
    "next_regular": 1.25,
    "previous": 0.25,
    "after": 0.25,
    "half": 0.6,
    "short_phrase": 1.1,
    "full_phrase": -0.8,
}


def load(path, digest):
    """Verify local, data-only coefficients before use."""
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Changed length model")
    model = json.loads(data)
    if model["format"] != FORMAT:
        raise ValueError("Unknown note value model")
    return model


def _vote(bank, chosen):
    bonus = np.zeros(len(bank.length))
    for k, (rows, weights) in enumerate(bank.neighbors):
        if len(rows):
            sl = slice(bank.first[k], bank.first[k + 1] if k + 1 < len(chosen) else None)
            bonus[sl] = (bank.length[sl, None] == chosen[rows]) @ weights
    return bonus


def choose(score, bank, weights, curves=None, *, vote=True):
    """One local ranking followed by a single simultaneous consistency vote."""
    features = bank.features.copy()
    quiet = np.ones(len(bank.start), bool)
    if curves is not None:
        features.update(acoustic(bank, score, curves))
        # Confirm a rest in the latter half of a repeated interval.
        times = bank.interval[:, None] * np.array([0.58, 0.68, 0.78])
        idx = np.rint(times / (scale(bank.contact[:, None]) * STEP)).astype(int)
        quiet = curves[np.arange(len(times))[:, None], idx.clip(0, SAMPLES - 1)].mean(axis=1) < 0.30
    if missing := weights.keys() - features.keys():
        raise ValueError(f"Unknown length features {missing}")
    logits = sum(float(w) * features[k].astype(float) for k, w in weights.items())
    if not weights or not np.isfinite(logits).all():
        raise ValueError("Invalid length weights")
    supported = features["original"] & features["half"] & (bank.short & quiet)[bank.index]
    # Do not stop a connected sustain at the most convenient half note.
    duty = bank.contact / np.maximum(bank.interval, 0.01)
    held = (bank.length > 2 * PPQ) & features["next"] & (duty[bank.index] > 0.72)
    logits += 4.0 * supported + held
    if vote:
        logits += 1.2 * _vote(bank, bank.choose(logits))
    return bank.choose(logits)


def rewrite(score: Score, model=None, *, audio_path=None) -> Score:
    """Re-estimate written stops. Supply an optional verified model and mixture WAV.

    Omitting the recording uses contact times and score context. Omitting
    the model selects fixed rules. Reallocate voices for overlapping notes.
    """
    if not score.notes:
        return score
    bank = options(score)
    curves = None if audio_path is None else measure(audio_path, score)
    weights = RULES if model is None else model["wave" if curves is not None else "contact"]
    lengths = choose(score, bank, weights, curves)
    return _write(score, bank.start, lengths)
