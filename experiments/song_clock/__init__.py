"""Estimate performed beats, meter changes and opening phase for a sung passage."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

import numpy as np

from experiments.conductor import Clock

from .bars import interpret, landmarks
from .clock import build
from .evidence import FPS, cues
from .follow import Policy, follow
from .ranking import evaluate
from .tempo import distribution

POLICIES = (
    Policy(),
    Policy(center=0.84, switch=1.55, lock=24.0, smooth=19.0, bar=0.75),
    Policy(center=1.05, switch=2.0, lock=12.0, vocal=1.7, mercy=1.4),
    Policy(center=1.48, switch=2.1, lock=20.0, smooth=20.0, bar=0.88),
    Policy(center=0.61, switch=1.75, lock=21.0, smooth=19.0, bar=0.95),
    Policy(center=1.05, switch=3.1, lock=26.0, smooth=32.0, bar=1.15, vocal=0.60),
    Policy(center=0.96, switch=1.25, lock=9.0, smooth=16.0, bar=0.72, mercy=2.0),
)


@dataclass
class Reading:
    clock: Clock
    score: float
    diagnostics: dict

    def as_dict(self):
        return {"clock": self.clock.as_dict(), "score": self.score, "diagnostics": self.diagnostics}


def _reading(e, tempo, base, path, bars, utility, edits, unit):
    clock = build(e, path, unit)
    terms = evaluate(e, tempo, clock, path)
    # The pulse search already measures duration compatibility in quarters.
    # Require additional support to promote an equivalent notation scale.
    terms["unit_prior"] = float(-0.35 * abs(np.log2(unit)))
    if unit == 1.5:
        # A local flourish is weak evidence for compound time. Compare
        # repeating thirds with halves across equal portions of the take.
        x = clock.position(e.rows[:, 0]) / unit
        contrast = np.cos(6 * np.pi * x) - np.cos(4 * np.pi * x)
        spans = np.floor(8 * (x - x.min()) / max(0.1, np.ptp(x))).clip(0, 7).astype(int)
        excess = np.bincount(spans, contrast, minlength=8) / np.maximum(
            1, np.bincount(spans, minlength=8)
        )
        terms["ternary"] = float(np.clip(2 * (np.median(excess) - 0.08), 0, 0.8))
    bars = [dict(row) for row in bars]
    if len(clock.meters) > len(bars):
        bars.insert(
            0,
            {
                "start": e.first,
                "beats": 0,
                "probability": 0.0,
                "downbeat": 0.0,
                "pickup": True,
                "change": 0,
            },
        )
    for j, row in enumerate(bars):
        row["start"] = float(clock.time(clock.bars[j]))
    score = float(sum(terms.values()))
    diagnostics = {
        "strategy": asdict(base.policy),
        "unit": unit,
        "use_edits": edits,
        "terms": terms,
        "local": bars,
        "path_value": float(base.utility),
        "meter_value": utility,
        "long_beats_seconds": (path.frames[1:][path.held[1:]] / FPS).tolist(),
    }
    return Reading(replace(clock, score=score), score, diagnostics)


def _paths(job):
    e, t, p = job
    return follow(e, t, p)


def paths(e, tempo, policies, workers):
    jobs = [(e, tempo, p) for p in policies]
    if workers == 1:
        return list(map(_paths, jobs))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_paths, jobs))


def uniform(e, path, unit):
    """Keep the physical pulse realization and infer a single meter and phase."""
    strength, _ = landmarks(e, path)
    options = []
    for count in path.policy.meters:
        for phase in range(count):
            offsets = (np.arange(len(path.frames)) + phase) % count
            mask = offsets == 0
            value = (strength[mask] - 2.28).sum() - 0.52 * (phase > 0)
            if count >= 4 and count % 2 == 0:
                value += 0.16 * (strength[offsets == count // 2] - 2.28).sum()
            value -= mask.sum() * (0.10 * (count == 2) + 0.55 * (count == 5) + 0.78 * (count == 6))
            options.append((value, int(count), offsets))
    _, count, phase = max(options, key=lambda x: x[0])
    fixed = replace(path, meter=np.full(len(phase), count), phase=phase)
    return replace(build(e, fixed, unit), source="one-signature")


def _diagnose(item, base):
    """Compare local beat counts with the other pulse hypotheses."""
    start = np.array([b["start"] for b in item.diagnostics["local"]])
    stop = np.r_[start[1:], item.clock.times[-1]]
    unit = item.diagnostics["unit"]
    at = item.clock.position(start) / unit
    span = item.clock.position(stop) / unit - at
    positions = np.array([c.position(start) for c in base])
    lengths = np.array([c.position(stop) - c.position(start) for c in base])
    absolute = (abs(positions - at) < 0.30).mean(0)
    local = (abs(lengths - span) < 0.35).mean(0)
    review = []
    for i, b in enumerate(item.diagnostics["local"]):
        b.update(elapsed_agreement=float(absolute[i]), count_agreement=float(local[i]))
        if b["probability"] < 0.60 or local[i] < 0.65 or absolute[i] < 0.60 or b["change"]:
            review.append(i)
    item.diagnostics.update(
        review_bars=review,
        elapsed_agreement=float(absolute.mean()),
        count_agreement=float(local.mean()),
        mean_bar_mass=float(np.mean([b["probability"] for b in item.diagnostics["local"]])),
    )


def _similar(first, second, at):
    # A pulse shift large enough to move a later note matters even when
    # both paths contain the same number of measures.
    a, b = first.clock, second.clock
    if np.mean(abs(a.position(at) - b.position(at)) < 0.25) < 0.90:
        return False
    if a.meters[0] != b.meters[0] or a.pickup != b.pickup:
        return False
    t = a.downbeats
    u = b.downbeats
    if not len(t) or not len(u):
        return False
    j = np.searchsorted(u, t)
    nearest = np.minimum(abs(u[(j - 1).clip(0)] - t), abs(u[j.clip(max=len(u) - 1)] - t))
    return (nearest < 0.18).mean() >= 0.88


def choose(e, tempo, bank, limit=5):
    """Rescore every trajectory under one objective, then retain distinct readings."""
    items = []
    ordinary = []
    path_for = {}
    for path in bank:
        for edits in (False, True):
            revised, bars, value = interpret(e, path, edits=edits)
            if edits and not any(b["change"] for b in bars):
                continue
            for unit in (1.0, 0.5, 1.5, 2.0):
                item = _reading(e, tempo, path, revised, bars, value, edits, unit)
                items.append(item)
                path_for[id(item)] = revised
                if unit == 1.0 and not edits:
                    ordinary.append(item.clock)
    for item in items:
        _diagnose(item, ordinary)
    order = sorted(items, key=lambda r: -r.score)
    # Reserve one place for the strongest rival written scale. This never
    # changes the first reading. Agreement here is descriptive, not a posterior.
    pick = [order[0]]
    main = pick[0].diagnostics["unit"]
    if limit >= 3:
        pick.append(next(r for r in order if r.diagnostics["unit"] != main))
    at = np.linspace(e.first, e.end, 121)
    for item in order[1:]:
        if len(pick) >= max(2, limit):
            break
        if not any(item is r or _similar(item, r, at) for r in pick):
            pick.append(item)
    pick.sort(key=lambda r: -r.score)
    for j, item in enumerate(pick):
        other = pick[1] if j == 0 else pick[0]
        item.diagnostics["margin"] = float(item.score - other.score)
    choice = pick[0]
    unedited = next(r for r in order if not r.diagnostics["use_edits"])
    fixed = uniform(e, path_for[id(choice)], main)
    straight = replace(
        fixed,
        times=np.linspace(fixed.times[0], fixed.times[-1], 2),
        quarters=fixed.quarters[[0, -1]],
        source="straight",
    )
    return pick[:limit], {"uniform": fixed, "straight": straight, "no_edits": unedited.clock}


def analyze(d, attacks, limit=5, *, workers=1, use_solo=True):
    if type(limit) is not int or limit < 1 or type(workers) is not int or not 1 <= workers <= 5:
        raise ValueError("Expected a positive limit and one to five workers")
    e = cues(d, attacks, use_solo=use_solo)
    tempo = distribution(e)
    options = paths(e, tempo, POLICIES, workers)
    return choose(e, tempo, options, limit)


def rank(d, attacks, limit=5, *, workers=1):
    """Rank clocks from anonymous 50 Hz beat and envelope arrays plus attacks.

    Pass Attack objects (part 12 is the predicted solo) or numeric rows of
    start, stop, pitch, solo flag and optional velocity/confidence pair.
    """
    return analyze(d, attacks, limit, workers=workers)[0]
