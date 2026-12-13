"""Portable parameters for performing a new score. Nothing here is indexed by note or time."""

import json
from dataclasses import asdict, dataclass, fields
from math import isfinite
from pathlib import Path

GROUPS = ("upper_strings", "lower_strings", "woodwind", "brass", "alto", "other")
RATE = 24000
VERSION = "inverse-orchestra/visiting-1"


def check(obj, ranges):
    for key, (low, high) in ranges.items():
        value = getattr(obj, key)
        if type(value) not in (int, float) or not (isfinite(value) and low <= value <= high):
            raise ValueError(f"{key} must be in [{low}, {high}]")


@dataclass(frozen=True)
class Gesture:
    tuning_cents: float = 0.0
    vibrato_rate: float = 1.0
    vibrato_depth: float = 0.74

    def __post_init__(self):
        check(
            self,
            {"tuning_cents": (-35, 35), "vibrato_rate": (0.7, 1.35), "vibrato_depth": (0.2, 1.3)},
        )


@dataclass(frozen=True)
class Ensemble:
    gesture: Gesture = Gesture()
    balance_db: tuple = (0.0,) * len(GROUPS)
    tilt_db: tuple = (0.0,) * len(GROUPS)

    def __post_init__(self):
        if not isinstance(self.gesture, Gesture):
            raise TypeError("Invalid performance gestures")
        for field in ("balance_db", "tilt_db"):
            row = tuple(getattr(self, field))
            if len(row) != len(GROUPS) or any(
                type(v) not in (int, float) or not -9 <= v <= 9 for v in row
            ):
                raise ValueError("Invalid section controls")
            object.__setattr__(self, field, row)


@dataclass(frozen=True)
class Hall:
    decay_s: float = 1.75
    late: float = 0.36

    def __post_init__(self):
        check(self, {"decay_s": (0.5, 3.8), "late": (0, 1.4)})


@dataclass(frozen=True)
class Recorder:
    bass_db: float = 0.0
    body_db: float = 0.0
    presence_db: float = 0.0
    air_db: float = 0.0
    side: float = 1.0

    def __post_init__(self):
        check(
            self,
            {
                "bass_db": (-10, 10),
                "body_db": (-8, 8),
                "presence_db": (-8, 8),
                "air_db": (-14, 12),
                "side": (0, 2.5),
            },
        )


@dataclass(frozen=True)
class Profile:
    ensemble: Ensemble = Ensemble()
    hall: Hall = Hall()
    recorder: Recorder = Recorder()

    def __post_init__(self):
        if not all(
            isinstance(value, kind)
            for value, kind in (
                (self.ensemble, Ensemble),
                (self.hall, Hall),
                (self.recorder, Recorder),
            )
        ):
            raise ValueError("Unexpected player, room or recording settings")

    @property
    def a4_hz(self):
        return 440 * 2 ** (self.ensemble.gesture.tuning_cents / 1200)

    def values(self):
        record = {"version": VERSION, **asdict(self)}
        for name in ("balance_db", "tilt_db"):
            record["ensemble"][name] = dict(zip(GROUPS, record["ensemble"][name], strict=True))
        return record

    def save(self, path):
        with Path(path).open("x") as f:
            json.dump(self.values(), f, allow_nan=False, sort_keys=True, indent=2)
            f.write("\n")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if set(data) != {"version", "ensemble", "hall", "recorder"} or data["version"] != VERSION:
            raise ValueError("Unrecognized profile")
        ensemble = data["ensemble"]
        if (
            set(ensemble) != {"gesture", "balance_db", "tilt_db"}
            or set(ensemble["gesture"]) != {f.name for f in fields(Gesture)}
            or set(data["recorder"]) != {f.name for f in fields(Recorder)}
            or set(data["hall"]) != {f.name for f in fields(Hall)}
        ):
            raise ValueError("Unexpected parameter names")
        for key in ("balance_db", "tilt_db"):
            if set(ensemble[key]) != set(GROUPS):
                raise ValueError("Expected registered section names")
            ensemble[key] = tuple(ensemble[key][k] for k in GROUPS)
        ensemble["gesture"] = Gesture(**ensemble["gesture"])
        return cls(Ensemble(**ensemble), Hall(**data["hall"]), Recorder(**data["recorder"]))


def average(left, right):
    """Equal-weight shared control."""

    def pair(x, y):
        if isinstance(x, tuple):
            return tuple(pair(i, j) for i, j in zip(x, y, strict=True))
        if isinstance(x, (float, int)):
            return round((x + y) / 2, 5)
        return type(x)(**{f.name: pair(getattr(x, f.name), getattr(y, f.name)) for f in fields(x)})

    return pair(left, right)
