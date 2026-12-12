"""Project accepted expression decisions onto an absolute engraving timeline."""

from collections import defaultdict
from itertools import pairwise

from symphony.expression import validate_expression
from symphony.expression.plan import LEVELS

from .rhythm import WHOLE

_EVENT_ORDER = {"stop": 0, "level": 1, "wedge": 2}


def expression_events(score, expression):
    if expression is None:
        return {}
    validate_expression(score, expression)
    parts = defaultdict(list)
    for mark in expression.dynamics:
        parts[mark.chair].append((mark.tick, "level", mark.level))
    for mark in expression.hairpins:
        parts[mark.chair].extend(
            ((mark.start, "wedge", mark.direction), (mark.stop, "stop", "stop"))
        )
    return {
        chair: sorted(events, key=lambda event: (event[0], _EVENT_ORDER[event[1]]))
        for chair, events in parts.items()
    }


def lily_commands():
    lines = []
    for level in LEVELS:
        lines.append(
            rf"""editorial{level.upper()} = #(make-dynamic-script #{{ """
            rf"""\markup \concat {{ \normal-text "(" \dynamic "{level}" \normal-text ")" }} #}})"""
        )
    return "\n".join(lines) + "\n\n"


def lily_voice(chair_code, end, events):
    """Keep staff expression in a single voice across polyphonic entries."""
    at = defaultdict(list)
    at[0] = []
    at[end] = []
    for tick, kind, value in events:
        at[tick].append((kind, value))
    result = []
    for a, b in pairwise(sorted(at)):
        neighbours = dict(at[a])
        symbols = []
        if "level" in neighbours:
            symbols.append(r"\editorial" + neighbours["level"].upper())
        elif "stop" in neighbours:
            symbols.append(r"\!")
        if "wedge" in neighbours:
            symbols.append(r"\<" if neighbours["wedge"] == "crescendo" else r"\>")
        result.append(f"s1*{b - a}/{WHOLE}" + "".join(symbols))
    return rf'\new Voice = "{chair_code}-expression" {{ ' + " ".join(result) + " }"
