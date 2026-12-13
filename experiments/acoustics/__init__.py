"""Learn a portable static studio from dry players and a mixed recording."""

from .loss import measure
from .profile import ChairTone, Profile
from .search import FitResult, Search, fit, fit_many
from .stage import DryTake, dry, mix, monaural, perform

__all__ = [
    "ChairTone",
    "DryTake",
    "FitResult",
    "Profile",
    "Search",
    "dry",
    "fit",
    "fit_many",
    "measure",
    "mix",
    "monaural",
    "perform",
]
