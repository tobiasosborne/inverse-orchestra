"""Read a written clock from acoustic pulses and attacks in seconds."""

from .clock import Clock


def alternatives(d, events, limit=8, *, model=None):
    """Rank distinct written grids. An optional model is a local .npz path."""
    from .reader import rank

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("Expected a positive number of alternatives")
    return rank(d, events, limit=limit, model=model)


def infer(d, events, *, model=None):
    return alternatives(d, events, 1, model=model)[0]


__all__ = ["Clock", "alternatives", "infer"]
