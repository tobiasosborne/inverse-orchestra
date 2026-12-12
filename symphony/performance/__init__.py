"""Versioned orchestral rendering API for symphony.score.Score."""

from .audition import make_audition_score, make_long_benchmark_score
from .cache import BlockCache, block_cache_key
from .config import (
    MAX_WORKERS_LIMIT,
    PERFORMANCE_VERSION,
    VALID_MODES,
    VALID_PRESETS,
    VALID_SEATINGS,
    ConductorPlan,
    ConductorPoint,
    DeskSpec,
    PerformanceConfig,
    PlayerSpec,
    RenderToggles,
    RoomConfig,
)
from .engine import (
    BlockStats,
    OrchestraRenderer,
    PlayerReceipt,
    RenderManifest,
    RenderResult,
    audio_digest,
    render_score,
    render_window,
    score_digest,
)
from .fallback import AcousticBackend, FallbackEngine, VoiceResolution
from .planner import ScheduledEvent, SharedConductorMap, TransitionSpec, build_conductor_map
from .room import StreamingConvolver, StreamingStageMixer, build_hall_ir
from .roster import build_chair_players, build_roster, section_size_for_chair

__all__ = [
    "MAX_WORKERS_LIMIT",
    "PERFORMANCE_VERSION",
    "VALID_MODES",
    "VALID_PRESETS",
    "VALID_SEATINGS",
    "AcousticBackend",
    "BlockCache",
    "BlockStats",
    "ConductorPlan",
    "ConductorPoint",
    "DeskSpec",
    "FallbackEngine",
    "OrchestraRenderer",
    "PerformanceConfig",
    "PlayerReceipt",
    "PlayerSpec",
    "RenderManifest",
    "RenderResult",
    "RenderToggles",
    "RoomConfig",
    "ScheduledEvent",
    "SharedConductorMap",
    "StreamingConvolver",
    "StreamingStageMixer",
    "TransitionSpec",
    "VoiceResolution",
    "audio_digest",
    "block_cache_key",
    "build_chair_players",
    "build_conductor_map",
    "build_hall_ir",
    "build_roster",
    "make_audition_score",
    "make_long_benchmark_score",
    "render_score",
    "render_window",
    "score_digest",
    "section_size_for_chair",
]
