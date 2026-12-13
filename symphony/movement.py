"""One orchestral performance, fixed proposals and competing score interpretations."""

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Literal

import numpy as np

from experiments import chamber_meter, conductor, denomination, longform
from experiments.chamber.length import interpret
from experiments.orchestral_evidence import Evidence
from experiments.values import revise

from .placement import place
from .quantize import arrange
from .score import Score, ticks
from .transcribe import RANKER


@dataclass(frozen=True)
class Reading:
    hearing: Literal["joint", "retimed", "alternative"] = "joint"
    pulse: Literal["integrated", "earlier", "local"] = "integrated"
    scale: Literal["original", "shorter", "longer", "regroup"] = "original"
    treatment: Literal["legacy", "raw", "phrase"] = "phrase"


PRIMARY = "integrated"
READINGS = {
    PRIMARY: Reading(),
    "legacy": Reading(pulse="earlier", treatment="legacy"),
    "earlier": Reading(pulse="earlier"),
    "local": Reading(pulse="local"),
    "untreated": Reading(treatment="raw"),
    "retimed": Reading(hearing="retimed"),
    "alternative": Reading(hearing="alternative"),
    "shorter": Reading(scale="shorter"),
    "longer": Reading(scale="longer"),
    "regroup": Reading(scale="regroup"),
}


def revalue(clock, choice):
    """Make an explicit alternative, preserving every physical bar edge and pulse time."""
    if choice == "original":
        return clock
    if choice == "regroup":
        alternate = {
            (4, 4): (2, 2),
            (2, 2): (4, 4),
            (3, 4): (6, 8),
            (6, 8): (3, 4),
            (2, 4): (4, 8),
            (4, 8): (2, 4),
            (3, 8): (6, 16),
            (6, 16): (3, 8),
        }
        meters = tuple(alternate.get(m, m) for m in clock.meters)
        factor = 1.0
    elif choice in ("shorter", "longer"):
        factor = 0.5 if choice == "shorter" else 2.0
        if any(d / factor not in (1, 2, 4, 8, 16, 32) for _, d in clock.meters):
            raise ValueError("Alternative outside the notatable unit range")
        meters = tuple((n, int(d / factor)) for n, d in clock.meters)
    else:
        raise ValueError("Unknown notation-scale hypothesis")
    result = replace(
        clock,
        quarters=clock.quarters * factor,
        bars=clock.bars * factor,
        pickup=clock.pickup * factor,
        meters=meters,
        source=clock.source + "/" + choice,
    )
    for edge in result.bars:
        ticks(edge)
    if not np.allclose(clock.time(clock.bars), result.time(result.bars), atol=1.0e-9, rtol=0):
        raise ValueError("Alternative changed physical bar positions")
    return result


def describe(clock):
    changes = []
    for i, signature in enumerate(clock.meters):
        if not i or clock.meters[i - 1] != signature:
            changes.append((i + 1, signature))
    return {
        "signatures": changes,
        "bars": len(clock.meters),
        "pickup": float(clock.pickup),
        "source": clock.source,
        "rank_score": float(clock.score),
    }


@dataclass(frozen=True)
class Draft:
    score: Score
    report: dict


class Movement:
    """Hold the clock source fixed for the duration and attack comparisons."""

    def __init__(self, mix, events: Evidence):
        self.pulses = {k: mix[k] for k in ("beat", "env")}
        self.evidence = events

    @cached_property
    def integrated(self):
        return longform.analyze(self.pulses, self.evidence.joint, limit=8)

    @cached_property
    def earlier(self):
        return conductor.alternatives(self.pulses, self.evidence.joint, limit=5, model=RANKER), {}

    @cached_property
    def local(self):
        return chamber_meter.alternatives(self.pulses, self.evidence.joint, limit=5), {}

    def draft(self, name):
        reading = READINGS[name]
        proposals = getattr(self.evidence, reading.hearing)
        options, analysis = getattr(self, reading.pulse)
        grid = revalue(options[0], reading.scale)
        if reading.treatment == "legacy":
            score = arrange(proposals, grid)
            placement = score.alignment()
            used = {n.attack for n in score.notes}
            placement["unwritten"] = [
                {"attack": i, "reason": "legacy_quantization"}
                for i in range(len(proposals))
                if i not in used
            ]
        else:
            score, placement = place(proposals, grid, keep_desks=False, separate_releases=True)
            if reading.treatment == "phrase":
                # Both revisions keep the starts and the selected event identities.
                score = interpret(revise(score, move=False))
                score.validate_evidence(placement["tolerance_seconds"])
        clock_margin = float(options[0].score - options[1].score) if len(options) >= 2 else None
        report = {
            "choice": name,
            "published": describe(grid),
            "clock": grid.as_dict(),
            "placement": placement,
            "alternatives": [describe(c) for c in options],
            "rank_margin": clock_margin,
            "review_pulse": clock_margin is None or clock_margin < 0.15,
            "review_unit": True,
            "pulse_diagnostics": analysis,
        }
        return Draft(score, report)

    def conventions(self):
        """Learned unit suggestions without changing the selected clock."""
        top = self.integrated[0][0]
        return [
            {"first": first + 1, "through": last, "units": answer.as_dict()}
            for first, last, answer in denomination.segments(top, self.evidence.joint)
        ]
