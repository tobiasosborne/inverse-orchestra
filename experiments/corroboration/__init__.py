"""One local proposal per detected attack, scored using independent recordings."""

from .model import Model, apply, features, fit

__all__ = ["Model", "apply", "features", "fit"]
