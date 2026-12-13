"""Portable, bounded studio settings. No notes, samples or fitted delays."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import ClassVar

from symphony.performance import RoomConfig

PIVOT_HZ = 1350.0


def _check(x, limit, name):
    if type(x) not in (int, float) or not math.isfinite(x) or abs(x) > limit:
        raise ValueError(f"{name} must be finite and within ±{limit} dB")


@dataclass(frozen=True)
class ChairTone:
    """Relative gain and high-minus-low shelf contrast, measured in dB."""

    chair: str
    gain_db: float = 0.0
    color_db: float = 0.0

    def __post_init__(self):
        if not isinstance(self.chair, str) or not re.fullmatch(r"S[0-9]{2}D[0-9]{2,9}", self.chair):
            raise ValueError("Expected a chair code such as S08D01")
        _check(self.gain_db, 18, "Chair gain")
        _check(self.color_db, 18, "Chair color")


@dataclass(frozen=True)
class Profile:
    """Static recording chain applied to dry player stems before spatialization.

    Chair adjustments are relative to the common level and color. The
    level is in dB relative to the dry take's configured master gain. The
    color control applies half its value above 1350 Hz, and the negative
    of half its value below, using a first-order complementary crossover.
    """

    VERSION: ClassVar[str] = "inverse-orchestra/studio-1"
    room: RoomConfig = field(default_factory=RoomConfig)
    level_db: float = 0.0
    color_db: float = 0.0
    chairs: tuple[ChairTone, ...] = ()

    def __post_init__(self):
        if not isinstance(self.room, RoomConfig):
            raise TypeError("Expected a RoomConfig")
        _check(self.level_db, 72, "Recorder gain")
        _check(self.color_db, 24, "Recorder color")
        if any(not isinstance(v, ChairTone) for v in self.chairs):
            raise TypeError("Expected ChairTone controls")
        ordered = tuple(sorted(self.chairs, key=lambda x: x.chair))
        if len(ordered) != len({v.chair for v in ordered}):
            raise ValueError("Duplicate chair")
        object.__setattr__(self, "chairs", ordered)

    def coefficients(self, chair):
        """Linear low and high band multipliers for an arbitrary chair."""
        level, color = self.level_db, self.color_db
        for c in self.chairs:
            if c.chair == chair:
                level += c.gain_db
                color += c.color_db
                break
        return 10 ** ((level - color / 2) / 20), 10 ** ((level + color / 2) / 20)

    def as_dict(self):
        return {
            "version": self.VERSION,
            "room": self.room.to_dict(),
            "level_db": self.level_db,
            "color_db": self.color_db,
            "chairs": [asdict(c) for c in self.chairs],
        }

    @classmethod
    def from_dict(cls, obj):
        keys = {"version", "room", "level_db", "color_db", "chairs"}
        if not isinstance(obj, dict) or set(obj) != keys or obj["version"] != cls.VERSION:
            raise ValueError("Unsupported studio profile")
        return cls(
            RoomConfig.from_dict(obj["room"]),
            obj["level_db"],
            obj["color_db"],
            tuple(ChairTone(**row) for row in obj["chairs"]),
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            json.dump(self.as_dict(), file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
