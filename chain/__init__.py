"""A differentiable instrument chain made of interchangeable parts. Start with chain/README.md."""

from .signal import FPS, HOP, SR, Notes, Signal
from .stage import Chain, Ensemble, Stage, build, load, register, save

__all__ = [
    "FPS", "HOP", "SR", "Chain", "Ensemble", "Notes", "Signal", "Stage", "build", "load", "register", "save",
]  # fmt: skip
