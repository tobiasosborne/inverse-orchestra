"""Mixture-only boundary refinement of individual duet player events."""

import numpy as np

from . import attack, release


def refine(models, fusion, *, s=None, levels=None, audio=None, recover=False, control=False):
    """Refine Fusion durations. Optionally propose extra violin notes from 16 kHz mono.

    With no source estimates, rank ends by event timing alone. With both estimated
    maps and harmonic levels, use the primary release model. The attack experiment
    additionally requires the original mono mix. Its control omits the classifier
    trained on isolated violin. The release control uses only the full feature model.
    """
    notes = np.asarray(fusion, dtype=float)
    if notes.ndim != 2 or notes.shape[1] != 4 or not np.isfinite(notes).all():
        raise ValueError("Expected finite [onset, end, MIDI, player] events")
    a, b, p, k = notes.T
    if np.any((b <= a) | (a < 0) | (p < 21) | (p > 108) | (p != p.round()) | ~np.isin(k, (0, 1))):
        raise ValueError("Invalid event")
    if (s is None) != (levels is None):
        raise ValueError("Expected both source maps and levels")
    notes = notes[np.argsort(a, kind="stable")]
    if recover:
        if s is None or audio is None:
            raise ValueError("Attack recovery requires the mixture, maps and levels")
        extra = attack.additions(models, notes, s, levels, audio, control)
        notes = np.vstack([notes, extra])
        notes = notes[np.argsort(notes[:, 0], kind="stable")]
    for k in (0, 1):
        ids = notes[:, 3] == k
        notes[ids] = release.refine_player(
            models, notes[ids], k, s, levels, control and not recover
        )
    return notes
