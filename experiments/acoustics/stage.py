"""Fixed-score player synthesis, studio playback and exact linear mix proposals."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from scipy.signal import butter, lfilter

from symphony.performance import (
    VALID_SEATINGS,
    PerformanceConfig,
    PlayerSpec,
    StreamingStageMixer,
    build_chair_players,
    build_roster,
    render_score,
    render_window,
    score_digest,
)
from symphony.score import Chair

from .profile import PIVOT_HZ, ChairTone, Profile

# Native hall IR is at most 4.2 s, early response at most 65 ms.
CONTEXT_S = 4.3
DEFAULT = Profile()


@dataclass(frozen=True)
class DryTake:
    """Mono float32 stems keyed by player, with optional left context.

    Each seating maps the same players to different stage positions.
    origin is the sample index of the *returned* region in the recording.
    discard left-hand preroll samples only after filtering and convolution.
    """

    stems: Mapping[str, np.ndarray]
    rosters: Mapping[str, tuple[PlayerSpec, ...]]
    sample_rate: int
    master_gain: float = 0.85
    origin: int = 0
    preroll: int = 0
    score_sha256: str | None = None

    def __post_init__(self):
        if type(self.sample_rate) is not int or not 8000 <= self.sample_rate <= 192000:
            raise ValueError("Unsupported sample rate")
        if not np.isfinite(self.master_gain) or not 0 < self.master_gain <= 4:
            raise ValueError("Unsupported master gain")
        if not self.stems or set(self.rosters) != set(VALID_SEATINGS):
            raise ValueError("Expected stems and both seating plans")
        if not all(type(v) is int and v >= 0 for v in (self.origin, self.preroll)):
            raise ValueError("Expected sample indices")
        columns = {}
        for pid, raw in self.stems.items():
            samples = np.asarray(raw, dtype=np.float32)
            if samples.ndim != 1 or not np.isfinite(samples).all() or len(samples) <= self.preroll:
                raise ValueError("Expected finite nonempty mono stems")
            if columns and len(samples) != len(next(iter(columns.values()))):
                raise ValueError("Stem lengths differ")
            samples = samples.view()
            samples.setflags(write=False)
            columns[pid] = samples
        layouts = {}
        for name, players in self.rosters.items():
            if len(players) != len(columns) or {v.player_id for v in players} != set(columns):
                raise ValueError("Seating plan and player stems disagree")
            layouts[name] = tuple(players)
        object.__setattr__(self, "stems", MappingProxyType(columns))
        object.__setattr__(self, "rosters", MappingProxyType(layouts))

    @property
    def samples(self):
        return len(next(iter(self.stems.values()))) - self.preroll

    @classmethod
    def from_chairs(cls, stems, sample_rate, *, master_gain=0.85):
        """Import aligned mono chair stems. One spatial position per chair."""
        config = PerformanceConfig(sample_rate=sample_rate, preset="solo")
        chairs = []
        for code in sorted(stems):
            ChairTone(code)
            chair = Chair(int(code[1:3]), int(code[4:]))
            if code != chair.code:
                raise ValueError("Expected canonical chair code")
            chairs.append(chair)
        layouts = {}
        for name in VALID_SEATINGS:
            use = replace(config, room=replace(config.room, seating=name))
            layouts[name] = tuple(build_chair_players(c, use)[0] for c in chairs)
        columns = {
            p.player_id: np.array(stems[p.chair_code], dtype=np.float32, copy=True)
            for p in layouts[name]
        }
        return cls(columns, layouts, sample_rate, master_gain)


def dry(score, config=None, *, start_s=0.0, end_s=None):
    """Synthesize the fixed Score once, without an active hall or limiter.

    An extracted window carries enough preceding dry audio for the hall.
    Keep the score, bank, seed and synthesis controls fixed across proposals.
    """
    config = config or PerformanceConfig()
    if start_s < 0 or (end_s is None and start_s):
        raise ValueError("Use both endpoints for a nonzero starting time")
    settings = replace(config, toggles=replace(config.toggles, room=False, limiter=False))
    args = {"config": settings, "return_audio": False, "return_player_stems": True}
    first = max(0.0, start_s - CONTEXT_S)
    result = (
        render_score(score, **args) if end_s is None else render_window(score, first, end_s, **args)
    )
    layouts = {}
    for seating in VALID_SEATINGS:
        cfg = replace(settings, room=replace(settings.room, seating=seating))
        players = build_roster(score, cfg)
        layouts[seating] = tuple(p for c in score.chairs for p in players[c.code])
    sr = settings.sample_rate
    return DryTake(
        result.player_stems,
        layouts,
        sr,
        settings.master_gain,
        round(start_s * sr),
        round(start_s * sr) - round(first * sr),
        score_digest(score),
    )


def _low(samples, sr):
    b, a = butter(1, PIVOT_HZ, fs=sr)
    return lfilter(b.astype(np.float32), a.astype(np.float32), samples, axis=0)


def _filtered(x, sr, lo, hi):
    if lo == hi:
        return x if lo == 1 else x * np.float32(lo)
    return x * np.float32(hi) + _low(x, sr) * np.float32(lo - hi)


def monaural(take, profile=DEFAULT):
    """Return post-color, pre-hall player signals, retaining left context."""
    return {
        p.player_id: _filtered(
            take.stems[p.player_id], take.sample_rate, *profile.coefficients(p.chair_code)
        )
        for p in take.rosters[profile.room.seating]
    }


def _render(take, room, players, columns):
    stage = StreamingStageMixer(
        tuple(players), room, take.sample_rate, master_gain=take.master_gain
    )
    return stage.process_block(columns, take.samples + take.preroll)


def mix(take, profile=DEFAULT):
    """Stereo [time, channel] playback, with no automatic peak normalization."""
    room = profile.room
    columns = monaural(take, profile)
    return _render(take, room, take.rosters[room.seating], columns)[take.preroll :]


def perform(score, profile=DEFAULT, config=None, *, start_s=0.0, end_s=None):
    """Play a fresh Score from a profile and a synthesis config alone."""
    return mix(dry(score, config, start_s=start_s, end_s=end_s), profile)


class Basis:
    """Exact chair remixes for one fixed hall, up to float32 roundoff.

    The native spatializer uses delays, filters, convolution and summation.
    These linear, time-invariant operators commute with the static shelf.
    Render one stereo signal per chair and split the shelf on that result.
    The original player-level mixer is used for every reported prediction.
    """

    def __init__(self, take, room, active):
        self.room = room
        groups = {}
        for p in take.rosters[room.seating]:
            key = p.chair_code if p.chair_code in active else None
            groups.setdefault(key, []).append(p)
        self.names = tuple(groups)
        self.grouped = frozenset(p.chair_code for p in groups.get(None, []))
        self.columns = np.empty((2 * len(groups), take.samples, 2), np.float32)
        for k, players in enumerate(groups.values()):
            y = _render(take, room, players, take.stems)
            lo = _low(y, take.sample_rate)[take.preroll :]
            self.columns[2 * k] = lo
            self.columns[2 * k + 1] = y[take.preroll :] - lo

    def render(self, profile):
        if profile.room != self.room:
            raise ValueError("Rebuild chair basis after changing the room")
        if any(c.chair in self.grouped for c in profile.chairs):
            raise ValueError("Unexpected adjustment on a grouped chair")
        coeff = np.array([profile.coefficients(c) for c in self.names], np.float32)
        flat = coeff.ravel() @ self.columns.reshape(coeff.size, -1)
        return flat.reshape(-1, 2)
