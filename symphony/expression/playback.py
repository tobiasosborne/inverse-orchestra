"""Translate an accepted contour to an optional, bounded release-shaping hint."""

from dataclasses import dataclass
from math import isfinite
from statistics import median

from .plan import validate_expression


@dataclass(frozen=True)
class PlaybackContour:
    chair: str
    start: int
    stop: int
    final_gain_db: float

    def gain_change(self, start: int, stop: int) -> float:
        """Return incremental gain during the overlap with a sounding note."""
        begin = max(self.start, start)
        end = min(self.stop, stop)
        return self.final_gain_db * max(0, end - begin) / (self.stop - self.start)


def playback_contours(score, plan, *, db_per_velocity=0.06, limit_db=3.0):
    """Make within-note gains while preserving selected measured attack velocities.

    The scale is an editorial control. The original mix-to-velocity conversion
    supplies no calibrated parts-level decibel mapping.
    """
    if (
        not isfinite(db_per_velocity)
        or not isfinite(limit_db)
        or db_per_velocity < 0
        or limit_db < 0
    ):
        raise ValueError("Expected finite nonnegative dynamics scales")
    validate_expression(score, plan)
    entries = []
    for hairpin in plan.hairpins:
        evidence = plan.supports[hairpin.support]
        velocities = evidence.velocities
        edge = 2 if len(velocities) >= 6 else 1
        change = db_per_velocity * (median(velocities[-edge:]) - median(velocities[:edge]))
        entries.append(
            PlaybackContour(
                hairpin.chair, hairpin.start, hairpin.stop, max(-limit_db, min(limit_db, change))
            )
        )
    return tuple(entries)
