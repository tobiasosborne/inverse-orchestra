"""Count intervals jointly with returning phrases in one anonymous performance."""

from dataclasses import asdict, replace

import numpy as np

from .. import Reading, uniform
from ..clock import build
from ..evidence import FPS, cues
from .anchors import anchors
from .chain import constraint, solve
from .links import proposals
from .meter import group
from .recurrence import correspondences

CONTROLS = ("no_recurrence", "no_persistence", "persistent", "rough", "uniform")
WEIGHT = 10.0


def assemble(options, selection):
    spans = [row[k] for row, k in zip(options, selection.index, strict=True)]
    count = np.array([v.count for v in spans], int)
    frames = np.concatenate([spans[0].frames[:1]] + [v.frames[1:] for v in spans])
    return frames, count


def division(e, frames):
    """Distinguish written dotted beats from occasional triplet figures."""
    t = e.rows[e.rows[:, 3] == 0, 0]
    at = np.interp(t * FPS, frames, np.arange(len(frames)))
    pulse = np.arange(len(frames) - 1)

    def supports(phase):
        pos = at - phase
        slot = np.rint(pos)
        return np.isin(pulse, np.unique(slot[abs(slot - pos) < 0.095]))

    thirds = float((supports(1 / 3) & supports(2 / 3)).mean())
    halves = float(supports(0.5).mean())
    unit = 1.5 if thirds > 0.36 and thirds > halves + 0.12 else 1.0
    return unit, {"thirds": thirds, "halves": halves}


def interpret(e, frames, counts=None, matches=(), *, style="primary"):
    unit, support = division(e, frames)
    settings = {
        "primary": (0.12, 1.25, True) if unit == 1.0 else (0.0, 1.25, False),
        "no_persistence": (0.0, 1.25, False),
        "persistent": (0.4, 2.6, True),
    }
    policy = group(e, frames, *settings[style], counts=counts, relations=matches)
    clock = replace(build(e, policy.path, unit), source="phrase-counts")
    return clock, policy, unit, support


def _links(a, options, chosen, independent):
    rough = np.diff(np.searchsorted(a.raw, a.frames))
    links = []
    for j, row in enumerate(options):
        best = row[chosen.index[j]]
        local = row[independent.index[j]]
        margin = chosen.margin[j]
        links.append(
            {
                "start": float(a.frames[j] / FPS),
                "end": float(a.frames[j + 1] / FPS),
                "count": int(best.count),
                "independent": int(local.count),
                "rough": int(rough[j]),
                "local_terms": {k: float(v) for k, v in best.support.items()},
                "local_options": [[int(v.count), v.score] for v in row],
                "conditional_margin": margin,
                "review": bool(
                    (margin is not None and margin < 1.0)
                    or best.count != rough[j]
                    or local.count != best.count
                ),
            }
        )
    return links


def _returns(matches, options, chosen, independent):
    records = []
    for pair in matches:
        rule = constraint(options, pair, WEIGHT)
        records.append(
            {
                **asdict(pair),
                "independent_error": rule.residual(independent.index),
                "selected_error": rule.residual(chosen.index),
                "cost": float(rule.cost(rule.residual(chosen.index))),
            }
        )
    return records


def analyze(d, attacks):
    """Return one Reading and five unranked control clocks.

    The inputs are beat and downbeat logits plus an envelope at 50 Hz,
    and predicted Attack objects or (onset, release, pitch, solo flag)
    rows with optional velocity and confidence. Part 12 designates the solo.
    There is no cross-performance state.
    """
    e = cues(d, attacks)
    a = anchors(e)
    return decode(e, a)


def decode(e, a):
    """Read the counted intervals and the physical landmarks separately."""
    options = proposals(e, a)
    rejected = []
    matches = correspondences(e, a, rejected=rejected)
    local = solve(options)
    chosen = solve(options, matches, WEIGHT) if matches else local
    frames, counts = assemble(options, chosen)
    clock, meter, unit, support = interpret(e, frames, counts, matches)
    controls = {
        "no_recurrence": interpret(e, assemble(options, local)[0])[0],
        "no_persistence": interpret(e, frames, counts, matches, style="no_persistence")[0],
        "persistent": interpret(e, frames, counts, matches, style="persistent")[0],
        "rough": interpret(e, a.raw)[0],
        "uniform": uniform(e, meter.path, unit),
    }
    diagnostics = {
        "unit": unit,
        "division": support,
        "prevailing_count": meter.main,
        "solver": chosen.solver,
        "count_score": chosen.utility,
        "meter_score": float(meter.score),
        "recurrence_weight": WEIGHT,
        "intervals": _links(a, options, chosen, local),
        "relations": _returns(matches, options, chosen, local),
        "rejected": [asdict(pair) for pair in rejected],
        "bar_edges": meter.edges,
    }
    score = float(chosen.utility + meter.score)
    return Reading(replace(clock, score=score), score, diagnostics), controls
