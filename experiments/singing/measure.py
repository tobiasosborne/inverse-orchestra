"""Fixed-time, one-pitch-per-frame melody and voicing decisions."""

import numpy as np

from . import PITCH_MIN, STEPS


def decision(presence, energy, threshold):
    """Find the most probable one-semitone band and refine within it."""
    left = np.pad(energy, ((0, 0), (1, 0), (0, 0)))[:, :-1]
    right = np.pad(energy, ((0, 0), (0, 1), (0, 0)))[:, 1:]
    center = energy + 0.63 * (left + right)
    i, j = np.indices(presence.shape)
    k = center.argmax(axis=1)
    mass = (energy + left + right)[i, k, j]
    offset = (right[i, k, j] - left[i, k, j]) / np.maximum(mass, 1.0e-7)
    return np.where(presence >= threshold, PITCH_MIN + (k + offset) / STEPS, 0.0)


def tally(gold, guess):
    mask = gold >= 0.0
    real = (gold > 0) & mask
    found = (guess > 0) & mask
    in_tune = real & found & (np.abs(gold - guess) <= 0.50)
    return np.array([mask.sum(), real.sum(), found.sum(), (found & real).sum(), in_tune.sum()], int)


def metrics(counts):
    frames, real, found, both, right = map(int, counts)
    return {
        "frames": frames,
        "reference": real,
        "predicted": found,
        "voiced_both": both,
        "correct": right,
        "pitch_f1": 2 * right / max(1, real + found),
        "voicing_f1": 2 * both / max(1, real + found),
        "false_alarm": (found - both) / max(1, frames - real),
        "conditional_pitch": right / max(1, both),
    }
