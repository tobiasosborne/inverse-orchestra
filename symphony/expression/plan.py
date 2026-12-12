"""Versioned editorial decisions bound to an immutable orchestral score."""

import json
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import pairwise
from math import isfinite
from pathlib import Path
from statistics import median
from typing import ClassVar

from experiments.provenance import _atomic_file, manifest_digest
from symphony.score import PPQ

LEVELS = ("p", "mp", "mf", "f")
WEDGES = ("crescendo", "diminuendo")


@dataclass(frozen=True)
class ExpressionConfig:
    """Conservative bounds in detector velocity units, musical pulses and seconds."""

    minimum_change: float = 13
    plateau_range: float = 7
    minimum_sections: int = 2
    minimum_texture_overlap: float = 0.60
    maximum_density_ratio: float = 1.65
    maximum_detached_shift: float = 0.40
    minimum_confidence: float = 0.35
    minimum_affinity: float = 0.24
    maximum_onset_error: float = 0.12

    def __post_init__(self):
        bounds = (
            (self.minimum_change, 1, 100),
            (self.plateau_range, 1, self.minimum_change),
            (self.minimum_texture_overlap, 0, 1),
            (self.maximum_density_ratio, 1, 10),
            (self.maximum_detached_shift, 0, 1),
            (self.minimum_confidence, 0, 1),
            (self.minimum_affinity, 0, 1),
            (self.maximum_onset_error, 0, 1),
        )
        if (
            type(self.minimum_sections) is not int
            or self.minimum_sections < 1
            or any(
                not isfinite(value) or not lower <= value <= upper for value, lower, upper in bounds
            )
        ):
            raise ValueError("Invalid expressive evidence thresholds")


@dataclass(frozen=True)
class Support:
    """Ensemble measurements associated with one plateau or directional contour."""

    kind: str
    start: int
    stop: int
    pulse_ticks: tuple[int, ...]
    velocities: tuple[float, ...]
    temporal_samples: tuple[int, ...]
    consensus_sections: tuple[int, ...]
    texture_overlap: float
    density_ratio: float
    detached_shift: float
    directional_agreement: float | None = None


@dataclass(frozen=True, order=True)
class Dynamic:
    chair: str
    tick: int
    level: str
    support: int


@dataclass(frozen=True, order=True)
class Hairpin:
    chair: str
    start: int
    stop: int
    direction: str
    support: int


def source_digest(score):
    return manifest_digest({"format": score.FORMAT, "ticks_per_quarter": PPQ, **asdict(score)})


@dataclass(frozen=True)
class ExpressionPlan:
    FORMAT: ClassVar[str] = "inverse-orchestra/expression-1"
    VELOCITY_SCOPE: ClassVar[str] = "mixed-ensemble-envelope"

    score_sha256: str
    config: ExpressionConfig
    supports: tuple[Support, ...]
    dynamics: tuple[Dynamic, ...]
    hairpins: tuple[Hairpin, ...]
    diagnostics: tuple[tuple[str, int], ...]

    def save(self, path):
        payload = {
            "format": self.FORMAT,
            "velocity_scope": self.VELOCITY_SCOPE,
            **asdict(self),
            "diagnostics": dict(self.diagnostics),
        }
        data = (json.dumps(payload, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()
        with _atomic_file(Path(path)) as stream:
            stream.write(data)

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if obj["format"] != cls.FORMAT or obj["velocity_scope"] != cls.VELOCITY_SCOPE:
            raise ValueError("Unsupported expression plan format or velocity scope")
        supports = []
        for value in obj["supports"]:
            value = dict(value)
            for name in ("pulse_ticks", "velocities", "temporal_samples", "consensus_sections"):
                value[name] = tuple(value[name])
            supports.append(Support(**value))
        return cls(
            obj["score_sha256"],
            ExpressionConfig(**obj["config"]),
            tuple(supports),
            tuple(Dynamic(**item) for item in obj["dynamics"]),
            tuple(Hairpin(**item) for item in obj["hairpins"]),
            tuple(sorted(obj["diagnostics"].items())),
        )


def validate_expression(score, plan, *, replay=False):
    """Verify score binding, attack anchors, evidence references, and mark collisions."""
    if not isinstance(plan, ExpressionPlan) or not re.fullmatch(r"[a-f0-9]{64}", plan.score_sha256):
        raise ValueError("Invalid expression plan")
    if source_digest(score) != plan.score_sha256:
        raise ValueError("Expression plan binds to a different score")
    end = score.bars[-1].stop
    starts = {(attack.chair.code, note.start) for note, attack in score.rows()}
    sections = {chair.section for chair in score.chairs}
    for evidence in plan.supports:
        n = len(evidence.pulse_ticks)
        if (
            evidence.kind not in (*WEDGES, "level")
            or not 0 <= evidence.start < evidence.stop <= end
            or len(evidence.velocities) != n
            or len(evidence.temporal_samples) != n
            or n < 3
            or evidence.start != evidence.pulse_ticks[0]
            or tuple(sorted(set(evidence.pulse_ticks))) != evidence.pulse_ticks
            or evidence.pulse_ticks[-1] >= evidence.stop
            or not all(1 <= velocity <= 127 for velocity in evidence.velocities)
            or not all(
                type(samples) is int and samples > 0 for samples in evidence.temporal_samples
            )
            or not evidence.consensus_sections
            or not set(evidence.consensus_sections) <= sections
            or not plan.config.minimum_texture_overlap <= evidence.texture_overlap <= 1
            or not 1 <= evidence.density_ratio <= plan.config.maximum_density_ratio
            or not 0 <= evidence.detached_shift <= plan.config.maximum_detached_shift
        ):
            raise ValueError("Invalid expression evidence")
        direction = evidence.directional_agreement
        if evidence.kind == "level":
            if direction is not None or (
                max(evidence.velocities) - min(evidence.velocities) > plan.config.plateau_range
            ):
                raise ValueError("A plateau requires level evidence")
        else:
            edge = 2 if n >= 6 else 1
            delta = median(evidence.velocities[-edge:]) - median(evidence.velocities[:edge])
            if (
                direction is None
                or not 0.78 <= direction <= 1
                or abs(delta) < plan.config.minimum_change
                or (delta > 0) != (evidence.kind == "crescendo")
            ):
                raise ValueError("A wedge requires directional evidence")

    used = set()
    occupied = defaultdict(list)
    intervals = defaultdict(list)

    def check_support(index, kind, start, stop):
        if (
            type(index) is not int
            or not 0 <= index < len(plan.supports)
            or plan.supports[index].kind != kind
            or not plan.supports[index].start <= start <= stop < plan.supports[index].stop
        ):
            raise ValueError("Mark is outside its supporting contour")
        used.add(index)

    for mark in plan.dynamics:
        key = mark.chair, mark.tick
        if (
            type(mark.tick) is not int
            or key not in starts
            or mark.tick in occupied[mark.chair]
            or mark.level not in LEVELS
        ):
            raise ValueError("Invalid or duplicate dynamic anchor")
        occupied[mark.chair].append(mark.tick)
        check_support(mark.support, "level", mark.tick, mark.tick)
    for wedge in plan.hairpins:
        if (
            type(wedge.start) is not int
            or type(wedge.stop) is not int
            or (wedge.chair, wedge.start) not in starts
            or (wedge.chair, wedge.stop) not in starts
            or wedge.start >= wedge.stop
            or wedge.direction not in WEDGES
        ):
            raise ValueError("Invalid hairpin anchors")
        check_support(wedge.support, wedge.direction, wedge.start, wedge.stop)
        intervals[wedge.chair].append((wedge.start, wedge.stop))
    for chair, spans in intervals.items():
        spans.sort()
        if any(b > c for (_, b), (c, _) in pairwise(spans)):
            raise ValueError(f"Overlapping hairpins in {chair}")
        ticks = sorted(occupied[chair])
        for start, stop in spans:
            next_mark = bisect_right(ticks, start)
            if next_mark < len(ticks) and ticks[next_mark] < stop:
                raise ValueError(f"Dynamic inside a hairpin in {chair}")
    if len(used) != len(plan.supports):
        raise ValueError("Unused expressive evidence")
    if len(dict(plan.diagnostics)) != len(plan.diagnostics) or any(
        type(count) is not int or count < 0 for _, count in plan.diagnostics
    ):
        raise ValueError("Invalid expression diagnostics")
    if replay:
        from .infer import infer_expression

        if infer_expression(score, plan.config) != plan:
            raise ValueError("Expression decisions do not reproduce on the supplied score")
