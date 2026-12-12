"""Waveform evidence for competing same-pitch players in polyphonic mixtures."""

import numpy as np

from . import lines, motion, partials

NAMES = motion.NAMES + lines.NAMES + motion.SHAPE + lines.CHECKS


def measure(audio_path, notes):
    """Return one float32 row per [onset seconds, end seconds, concert MIDI].

    NAMES gives columns in order. Other pitches in notes downweight shared
    partials. The same pitch is never subtracted from itself. The first
    640 ms of a note are used, with at least 46 ms of waveform context.
    """
    notes = np.asarray(notes, dtype=float)
    if notes.ndim != 2 or notes.shape[1] != 3 or not np.isfinite(notes).all():
        raise ValueError("Expected finite Nx3 notes")
    if np.any(
        (notes[:, 0] < 0) | (notes[:, 1] <= notes[:, 0]) | (notes[:, 2] < 0) | (notes[:, 2] > 127)
    ):
        raise ValueError("Invalid onset, end or MIDI pitch")
    result = np.empty((len(notes), len(NAMES)), np.float32)
    if not len(notes):
        return result
    for ix, x, context in partials.signals(audio_path, notes):
        field = partials.extract(x, notes[ix], context)
        aligned, features = motion.motion(field)
        steady, shape = motion.shape(field, x, aligned)
        spectral, checks = lines.lines(field, aligned, steady)
        result[ix] = np.column_stack([*features, *spectral, *shape, *checks])
        result[ix[field.weights.sum(axis=1) == 0]] = 0
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite beating measurement")
    return result
