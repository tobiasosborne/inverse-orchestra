"""Audit discrete note proposals with local waveform residuals at 16 kHz."""

from .loss import Settings
from .tone import fit_players


def proposals(score, evidence):
    """Use only the original score and optional detector support."""
    from .candidates import generate

    return generate(score, evidence)


def revise(score, y, evidence=None, *, clock=None, policy=None, settings=None):
    """Return a new score, the compact opening fit and an edit ledger."""
    from .editor import revise as select

    return select(score, y, evidence, clock=clock, policy=policy, settings=settings)


__all__ = ["Settings", "fit_players", "proposals", "revise"]
