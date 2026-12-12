"""Competing full-performance clocks from anonymous attacks and 50 Hz evidence."""

from .reader import analyze


def alternatives(d, events, limit=8):
    """Return at most limit ranked experiments.conductor.Clock readings."""
    return analyze(d, events, limit)[0]


def infer(d, events):
    return alternatives(d, events, limit=1)[0]


__all__ = ["alternatives", "infer"]
