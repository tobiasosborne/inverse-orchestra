"""Conservative, opt-in orchestral expression in a separate score-bound sidecar."""

from .infer import infer_expression
from .plan import Dynamic, ExpressionConfig, ExpressionPlan, Hairpin, Support, validate_expression
from .playback import PlaybackContour, playback_contours

__all__ = [
    "Dynamic",
    "ExpressionConfig",
    "ExpressionPlan",
    "Hairpin",
    "PlaybackContour",
    "Support",
    "infer_expression",
    "playback_contours",
    "validate_expression",
]
