"""Versioned, serializable configuration for orchestral section rendering."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any

from experiments.library.features import H
from experiments.library.play import Player

PERFORMANCE_VERSION = "inverse-orchestra/performance-2"
MAX_WORKERS_LIMIT = 6
VALID_MODES = ("performance", "readback")
VALID_SEATINGS = ("european", "american")
VALID_PRESETS = ("orchestra", "chamber_orchestra", "chamber", "solo")
VALID_ARTICULATIONS = ("normal", "legato", "short", "accent", "pizzicato")


def canonical_json(payload: Any) -> str:
    """Serialize configuration or provenance data deterministically."""
    return json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))


def stable_hash(payload: Any) -> str:
    """Return a SHA-256 hex digest over canonical JSON."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _check_finite_range(name: str, value: float, lo: float, hi: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric")
    if not isfinite(value) or not (lo <= float(value) <= hi):
        raise ValueError(f"{name} must lie in [{lo}, {hi}], got {value}")


def _check_bool(name: str, value: Any) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")


def _check_int_range(name: str, value: Any, lo: int, hi: int) -> None:
    if type(value) is not int or not (lo <= value <= hi):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")


@dataclass(frozen=True)
class RenderToggles:
    """Explicit, reproducible ablation toggles and expression scales."""

    humanize_timing: bool = True
    humanize_tuning: bool = True
    humanize_vibrato: bool = True
    humanize_timbre: bool = True
    phrase_timing: bool = True
    phrase_dynamics: bool = True
    physical_transitions: bool = True
    gestures: bool = True
    use_score_velocities: bool = True
    room: bool = True
    limiter: bool = False
    timing_scale: float = 1.0
    tuning_scale: float = 1.0
    vibrato_scale: float = 1.0
    rubato_scale: float = 1.0
    transition_scale: float = 1.0
    gesture_scale: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "humanize_timing",
            "humanize_tuning",
            "humanize_vibrato",
            "humanize_timbre",
            "phrase_timing",
            "phrase_dynamics",
            "physical_transitions",
            "gestures",
            "use_score_velocities",
            "room",
            "limiter",
        ):
            _check_bool(name, getattr(self, name))
        for name in (
            "timing_scale",
            "tuning_scale",
            "vibrato_scale",
            "rubato_scale",
            "transition_scale",
            "gesture_scale",
        ):
            _check_finite_range(name, getattr(self, name), 0.0, 2.0)

    def dry_dict(self) -> dict[str, Any]:
        """Subset of toggles that affect dry player synthesis."""
        data = asdict(self)
        data.pop("room")
        data.pop("limiter")
        return data

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RenderToggles:
        return cls(**data)


@dataclass(frozen=True)
class RoomConfig:
    """Concert hall geometry, seating layout, early reflections and multi-band decay."""

    wet: float = 0.34
    early_level: float = 0.28
    rt60_low_s: float = 2.05
    rt60_mid_s: float = 1.75
    rt60_high_s: float = 1.15
    predelay_s: float = 0.028
    hall_width: float = 1.0
    distance_damping: float = 1.0
    seating: str = "european"
    room_seed: int = 971

    def __post_init__(self) -> None:
        _check_finite_range("wet", self.wet, 0.0, 1.0)
        _check_finite_range("early_level", self.early_level, 0.0, 1.0)
        _check_finite_range("rt60_low_s", self.rt60_low_s, 0.15, 6.0)
        _check_finite_range("rt60_mid_s", self.rt60_mid_s, 0.15, 6.0)
        _check_finite_range("rt60_high_s", self.rt60_high_s, 0.10, 5.0)
        _check_finite_range("predelay_s", self.predelay_s, 0.0, 0.12)
        _check_finite_range("hall_width", self.hall_width, 0.0, 1.5)
        _check_finite_range("distance_damping", self.distance_damping, 0.0, 2.0)
        if self.seating not in VALID_SEATINGS:
            raise ValueError(f"seating must be one of {VALID_SEATINGS}")
        _check_int_range("room_seed", self.room_seed, 0, 2**31 - 1)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomConfig:
        return cls(**data)


@dataclass(frozen=True)
class ConductorPoint:
    """Shared tempo elasticity and dynamic shaping waypoint in written score ticks."""

    tick: int
    tempo_scale: float = 1.0
    dynamic_db: float = 0.0

    def __post_init__(self) -> None:
        _check_int_range("tick", self.tick, 0, 10**9)
        _check_finite_range("tempo_scale", self.tempo_scale, 0.5, 2.0)
        _check_finite_range("dynamic_db", self.dynamic_db, -18.0, 18.0)


@dataclass(frozen=True)
class ConductorPlan:
    """Explicit shared phrasing map applied uniformly across all desks."""

    points: tuple[ConductorPoint, ...] = ()

    def __post_init__(self) -> None:
        pts = tuple(self.points)
        object.__setattr__(self, "points", pts)
        for i, pt in enumerate(pts):
            if not isinstance(pt, ConductorPoint):
                raise TypeError("ConductorPlan points must be ConductorPoint instances")
            if i > 0 and pt.tick <= pts[i - 1].tick:
                raise ValueError("ConductorPlan ticks must be strictly increasing")

    def to_dict(self) -> dict[str, Any]:
        return {"points": [asdict(p) for p in self.points]}

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ConductorPlan | None:
        if data is None:
            return None
        return cls(tuple(ConductorPoint(**p) for p in data.get("points", ())))


@dataclass(frozen=True)
class DeskSpec:
    """Per-chair (desk) ensemble configuration overrides."""

    section_size: int | None = None
    articulation: str = "normal"
    gain_db: float = 0.0
    stage_x_offset: float = 0.0
    stage_y_offset: float = 0.0

    def __post_init__(self) -> None:
        if self.section_size is not None:
            _check_int_range("section_size", self.section_size, 1, 24)
        if self.articulation not in VALID_ARTICULATIONS:
            raise ValueError(f"articulation must be one of {VALID_ARTICULATIONS}")
        _check_finite_range("gain_db", self.gain_db, -24.0, 12.0)
        _check_finite_range("stage_x_offset", self.stage_x_offset, -1.0, 1.0)
        _check_finite_range("stage_y_offset", self.stage_y_offset, -0.5, 0.5)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeskSpec:
        return cls(**data)


@dataclass(frozen=True)
class PlayerSpec:
    """Complete immutable description of one individual orchestral musician."""

    player_id: str
    chair_code: str
    section: int
    desk: int
    member_index: int
    section_size: int
    family: str
    role: str = "section"
    seed: int = 0
    tilt_db_per_octave: float = 0.0
    detune_cents: float = 0.0
    vibrato_hz: float | None = None
    vibrato_cents: float | None = None
    vibrato_delay_s: float = 0.09
    attack_scale: float = 1.0
    release_scale: float = 1.0
    noise_scale: float = 1.0
    motion_scale: float = 1.0
    harmonic_db: tuple[float, ...] = ()
    onset_bias_s: float = 0.0
    onset_jitter_s: float = 0.008
    intonation_drift_cents: float = 1.5
    portamento_propensity: float = 0.35
    gain_db: float = 0.0
    stage_x: float = 0.0
    stage_y: float = 0.35

    def __post_init__(self) -> None:
        object.__setattr__(self, "harmonic_db", tuple(float(v) for v in self.harmonic_db))
        if not self.player_id or not self.chair_code or not self.family:
            raise ValueError("player_id, chair_code and family must be non-empty")
        _check_int_range("section", self.section, 0, 100)
        _check_int_range("desk", self.desk, 1, 10**9)
        _check_int_range("member_index", self.member_index, 0, 64)
        _check_int_range("section_size", self.section_size, 1, 64)
        if self.role not in ("principal", "section", "soloist"):
            raise ValueError("Invalid player role")
        _check_int_range("seed", self.seed, 0, 2**31 - 1)
        _check_finite_range("tilt_db_per_octave", self.tilt_db_per_octave, -8.0, 8.0)
        _check_finite_range("detune_cents", self.detune_cents, -100.0, 100.0)
        if self.vibrato_hz is not None:
            _check_finite_range("vibrato_hz", self.vibrato_hz, 0.0, 12.0)
        if self.vibrato_cents is not None:
            _check_finite_range("vibrato_cents", self.vibrato_cents, 0.0, 100.0)
        _check_finite_range("vibrato_delay_s", self.vibrato_delay_s, 0.0, 0.6)
        _check_finite_range("attack_scale", self.attack_scale, 0.25, 4.0)
        _check_finite_range("release_scale", self.release_scale, 0.25, 4.0)
        _check_finite_range("noise_scale", self.noise_scale, 0.0, 3.0)
        _check_finite_range("motion_scale", self.motion_scale, 0.0, 2.0)
        if len(self.harmonic_db) > len(H):
            raise ValueError(f"harmonic_db length exceeds {len(H)}")
        for v in self.harmonic_db:
            _check_finite_range("harmonic_db", v, -15.0, 15.0)
        _check_finite_range("onset_bias_s", self.onset_bias_s, -0.05, 0.05)
        _check_finite_range("onset_jitter_s", self.onset_jitter_s, 0.0, 0.05)
        _check_finite_range("intonation_drift_cents", self.intonation_drift_cents, 0.0, 25.0)
        _check_finite_range("portamento_propensity", self.portamento_propensity, 0.0, 1.0)
        _check_finite_range("gain_db", self.gain_db, -30.0, 18.0)
        _check_finite_range("stage_x", self.stage_x, -1.0, 1.0)
        _check_finite_range("stage_y", self.stage_y, 0.0, 1.0)

    def to_library_player(
        self,
        *,
        detune_cents: float | None = None,
        vibrato_hz: float | None = None,
        vibrato_cents: float | None = None,
        attack_scale: float | None = None,
        release_scale: float | None = None,
        noise_scale: float | None = None,
        motion_scale: float | None = None,
    ) -> Player:
        """Build an experiments.library.play.Player bounded to valid library limits."""

        def clamp(val: float, lo: float, hi: float) -> float:
            return float(min(hi, max(lo, val)))

        v_hz = self.vibrato_hz if vibrato_hz is None else vibrato_hz
        v_cents = self.vibrato_cents if vibrato_cents is None else vibrato_cents
        return Player(
            family=self.family,
            tilt_db_per_octave=clamp(self.tilt_db_per_octave, -8.0, 8.0),
            detune_cents=clamp(
                self.detune_cents if detune_cents is None else detune_cents, -100.0, 100.0
            ),
            vibrato_hz=None if v_hz is None else clamp(v_hz, 0.0, 12.0),
            vibrato_cents=None if v_cents is None else clamp(v_cents, 0.0, 100.0),
            attack_scale=clamp(
                self.attack_scale if attack_scale is None else attack_scale, 0.25, 4.0
            ),
            release_scale=clamp(
                self.release_scale if release_scale is None else release_scale, 0.25, 4.0
            ),
            noise_scale=clamp(self.noise_scale if noise_scale is None else noise_scale, 0.0, 3.0),
            motion_scale=clamp(
                self.motion_scale if motion_scale is None else motion_scale, 0.0, 2.0
            ),
            harmonic_db=self.harmonic_db,
            seed=self.seed,
        )

    def dry_dict(self) -> dict[str, Any]:
        """Dry synthesis identity (excludes stage placement so room edits hit cache)."""
        data = asdict(self)
        data.pop("stage_x")
        data.pop("stage_y")
        return data

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PerformanceConfig:
    """Top-level versioned rendering configuration."""

    version: str = PERFORMANCE_VERSION
    mode: str = "readback"
    sample_rate: int = 24000
    a4_hz: float = 440.0
    seed: int = 2026
    preset: str = "orchestra"
    bank_path: str | None = None
    allow_fallback: bool = True
    block_seconds: float = 12.0
    tail_seconds: float = 2.8
    max_workers: int = 4
    cache_dir: str | None = None
    cache_max_bytes: int = 2_400_000_000
    master_gain: float = 0.85
    desks: dict[str, DeskSpec] = field(default_factory=dict)
    player_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    toggles: RenderToggles = field(default_factory=RenderToggles)
    room: RoomConfig = field(default_factory=RoomConfig)
    conductor: ConductorPlan | None = None

    def __post_init__(self) -> None:
        if self.version != PERFORMANCE_VERSION:
            raise ValueError(f"Unsupported performance config version: {self.version}")
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {self.mode!r}")
        _check_int_range("sample_rate", self.sample_rate, 8000, 192000)
        _check_finite_range("a4_hz", self.a4_hz, 400.0, 480.0)
        _check_int_range("seed", self.seed, 0, 2**31 - 1)
        if self.preset not in VALID_PRESETS:
            raise ValueError(f"preset must be one of {VALID_PRESETS}, got {self.preset!r}")
        if self.bank_path is not None:
            object.__setattr__(self, "bank_path", str(Path(self.bank_path)))
        _check_bool("allow_fallback", self.allow_fallback)
        _check_finite_range("block_seconds", self.block_seconds, 0.5, 120.0)
        _check_finite_range("tail_seconds", self.tail_seconds, 0.1, 10.0)
        _check_int_range("max_workers", self.max_workers, 1, MAX_WORKERS_LIMIT)
        if self.cache_dir is not None:
            object.__setattr__(self, "cache_dir", str(Path(self.cache_dir)))
        _check_int_range("cache_max_bytes", self.cache_max_bytes, 1_000_000, 3_500_000_000)
        _check_finite_range("master_gain", self.master_gain, 0.01, 4.0)
        if not isinstance(self.toggles, RenderToggles):
            raise TypeError("toggles must be a RenderToggles instance")
        if not isinstance(self.room, RoomConfig):
            raise TypeError("room must be a RoomConfig instance")
        if self.conductor is not None and not isinstance(self.conductor, ConductorPlan):
            raise TypeError("conductor must be a ConductorPlan or None")
        clean_desks = {}
        for k, v in self.desks.items():
            if not isinstance(k, str) or not k:
                raise ValueError("Desk override keys must be chair codes")
            clean_desks[k] = v if isinstance(v, DeskSpec) else DeskSpec.from_dict(v)
        object.__setattr__(self, "desks", clean_desks)
        clean_overrides = {}
        for pid, ov in self.player_overrides.items():
            if not isinstance(pid, str) or not isinstance(ov, dict):
                raise TypeError("player_overrides must map player_id -> dict")
            clean_overrides[pid] = dict(ov)
        object.__setattr__(self, "player_overrides", clean_overrides)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "mode": self.mode,
            "sample_rate": self.sample_rate,
            "a4_hz": self.a4_hz,
            "seed": self.seed,
            "preset": self.preset,
            "bank_path": self.bank_path,
            "allow_fallback": self.allow_fallback,
            "block_seconds": self.block_seconds,
            "tail_seconds": self.tail_seconds,
            "max_workers": self.max_workers,
            "cache_dir": self.cache_dir,
            "cache_max_bytes": self.cache_max_bytes,
            "master_gain": self.master_gain,
            "desks": {k: v.to_dict() for k, v in sorted(self.desks.items())},
            "player_overrides": {k: dict(v) for k, v in sorted(self.player_overrides.items())},
            "toggles": self.toggles.to_dict(),
            "room": self.room.to_dict(),
            "conductor": None if self.conductor is None else self.conductor.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerformanceConfig:
        payload = dict(data)
        payload["desks"] = {k: DeskSpec.from_dict(v) for k, v in payload.get("desks", {}).items()}
        payload["toggles"] = RenderToggles.from_dict(payload.get("toggles", {}))
        payload["room"] = RoomConfig.from_dict(payload.get("room", {}))
        payload["conductor"] = ConductorPlan.from_dict(payload.get("conductor"))
        return cls(**payload)

    def digest(self) -> str:
        return stable_hash(self.to_dict())
