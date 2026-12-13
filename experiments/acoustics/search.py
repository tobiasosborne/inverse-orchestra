"""Bounded coordinate search on a single, static studio profile."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .loss import Criterion, read_audio
from .profile import ChairTone, Profile
from .stage import Basis, DryTake, mix


@dataclass(frozen=True)
class Search:
    """One budget for all recordings in a comparison."""

    rounds: int = 5
    max_chairs: int = 8
    fit_room: bool = True
    fit_color: bool = True
    objective: str = "guarded"
    penalty: float = 0.0005

    def __post_init__(self):
        if type(self.rounds) is not int or not 1 <= self.rounds <= 10:
            raise ValueError("Expected 1 to 10 rounds")
        if type(self.max_chairs) is not int or not 0 <= self.max_chairs <= 32:
            raise ValueError("Expected 0 to 32 fitted chairs")
        if self.objective not in {"guarded", "hybrid", "spectral", "signed"}:
            raise ValueError("Unknown search objective")
        if not 0 <= self.penalty <= 1:
            raise ValueError("Invalid regularization weight")


@dataclass(frozen=True)
class FitResult:
    profile: Profile
    level_only: Profile
    settings: Search
    initial_cost: float
    final_cost: float
    evaluations: int
    trace: list[dict]
    training_correlation_q25: float
    signed_weight: float

    def as_dict(self):
        return {
            "profile": self.profile.as_dict(),
            "level_only": self.level_only.as_dict(),
            "settings": asdict(self.settings),
            "initial_cost": self.initial_cost,
            "final_cost": self.final_cost,
            "evaluations": self.evaluations,
            "trace": self.trace,
            "training_correlation_q25": self.training_correlation_q25,
            "signed_weight": self.signed_weight,
        }


def _criterion(take, target):
    if isinstance(target, (str, Path)):
        target = read_audio(target, take.sample_rate, take.origin, take.samples)
    return Criterion(target, take.sample_rate)


def _chairs(takes, limit):
    energies = defaultdict(float)
    for take in takes:
        for p in take.rosters["european"]:
            x = take.stems[p.player_id][take.preroll :]
            energies[p.chair_code] += float(np.mean(x * x, dtype=np.float64))
    largest = max(energies.values())
    if not largest > 1e-14:
        raise ValueError("No dry signal to calibrate")
    ordered = sorted(energies, key=lambda k: -energies[k])
    return [k for k in ordered[:limit] if energies[k] > 1e-4 * largest], set(energies)


def _prior(profile):
    room = profile.room
    cost = (profile.color_db / 12) ** 2
    cost += ((room.wet - 0.34) / 0.38) ** 2 + ((room.early_level - 0.28) / 0.4) ** 2
    cost += ((room.hall_width - 1) / 0.55) ** 2 + (np.log(room.rt60_mid_s / 1.75) / 0.8) ** 2
    for c in profile.chairs:
        cost += ((c.gain_db / 7) ** 2 + (c.color_db / 10) ** 2) / len(profile.chairs)
    return float(cost)


def _center(profile):
    """Remove the gain and shelf ambiguity when every chair is fitted."""
    if not profile.chairs:
        return profile
    g = sum(c.gain_db for c in profile.chairs) / len(profile.chairs)
    t = sum(c.color_db for c in profile.chairs) / len(profile.chairs)
    if abs(profile.level_db + g) > 72 or abs(profile.color_db + t) > 24:
        return profile
    if any(abs(c.gain_db - g) > 18 or abs(c.color_db - t) > 18 for c in profile.chairs):
        return profile
    return replace(
        profile,
        level_db=profile.level_db + g,
        color_db=profile.color_db + t,
        chairs=tuple(
            replace(c, gain_db=c.gain_db - g, color_db=c.color_db - t) for c in profile.chairs
        ),
    )


def _move(profile, path, value):
    group, key = path
    if group == "room":
        if key == "rt60_mid_s":
            # The fitted low/mid/high decay ratios are deliberately fixed.
            changes = {
                name: value * ratio
                for name, ratio in (
                    ("rt60_low_s", 2.05 / 1.75),
                    ("rt60_mid_s", 1.0),
                    ("rt60_high_s", 1.15 / 1.75),
                )
            }
        else:
            changes = {key: value}
        return replace(profile, room=replace(profile.room, **changes))
    if group == "recorder":
        return replace(profile, **{key: value})
    return replace(
        profile,
        chairs=tuple(replace(c, **{key: value}) if c.chair == group else c for c in profile.chairs),
    )


def fit_many(pairs, *, settings=None):
    """Fit (DryTake, aligned target) pairs, weighting each passage equally.

    A target may be a PCM array for the exact interval, or a filename
    containing the complete recording. No time alignment is estimated.
    """
    settings = settings or Search()
    pairs = list(pairs)
    if not pairs or any(not isinstance(t, DryTake) for t, _ in pairs):
        raise ValueError("Expected one or more dry takes and reference signals")
    takes = [t for t, _ in pairs]
    active, roster = _chairs(takes, settings.max_chairs)
    comparisons = [_criterion(t, x) for t, x in pairs]
    # A fair level-only baseline is the training geometric mean of the
    # recording/render RMS ratios. It is never refitted on evaluation data.
    offsets = []
    coherence = []
    for take, check in zip(takes, comparisons, strict=True):
        x = check.channels(mix(take))
        energy = np.sum(x * x, dtype=np.float64)
        if not energy > 1e-14:
            raise ValueError("Degenerate rendered passage")
        offsets.append(10 * np.log10(check.energy / energy))
        coherence.extend(check.coherence(x, take.sample_rate))
    # Fix the signed weight once using the default mix. Incoherent phases
    # should not cause a chair to disappear merely to reduce a cross term.
    q25 = float(np.quantile(coherence, 0.25)) if coherence else 0.0
    weight = {
        "signed": 1.0,
        "spectral": 0.0,
        "hybrid": 0.22,
        "guarded": 0.01 + 0.21 * max(0.0, q25),
    }[settings.objective]
    initial = float(np.clip(np.mean(offsets), -48, 48))
    baseline = Profile(level_db=initial)
    state = replace(baseline, chairs=tuple(ChairTone(k) for k in active))
    evaluations = 0
    trace = []

    def cost(profile, bases=None):
        nonlocal evaluations
        evaluations += 1
        total = 0.0
        for j, (take, check) in enumerate(zip(takes, comparisons, strict=True)):
            y = mix(take, profile) if bases is None else bases[j].render(profile)
            if settings.objective == "signed":
                total += check.raw(y)
            else:
                metrics = check.measure(y)
                total += weight * metrics.signed + (1 - weight) * metrics.spectral
        return total / len(takes) + settings.penalty * _prior(
            _center(profile) if set(active) == roster else profile
        )

    best = first = cost(state)
    bases = None

    def step(path, old, delta, lo=None, hi=None):
        nonlocal state, best
        if delta is None:
            values = ["american" if old == "european" else "european"]
        else:
            values = [float(np.clip(old + d, lo, hi)) for d in (-delta, delta)]
        previous = state
        record = {
            "round": round_no,
            "control": list(path),
            "from": old,
            "trials": [],
            "chosen": old,
        }
        for v in values:
            if v == old:
                continue
            proposal = _move(previous, path, v)
            trial = cost(proposal, None if path[0] == "room" else bases)
            record["trials"].append([v, trial])
            if trial < best - 1e-9:
                state, best = proposal, trial
                record["chosen"] = v
        record["cost"] = best
        trace.append(record)

    for round_no in range(settings.rounds):
        scale = 0.59**round_no
        if settings.fit_room:
            step(("room", "seating"), state.room.seating, None)
            for name, size, lo, hi in (
                ("hall_width", 0.30, 0.28, 1.35),
                ("wet", 0.19, 0.02, 0.85),
                ("rt60_mid_s", 0.80, 0.45, 3.8),
                ("early_level", 0.16, 0, 0.72),
            ):
                step(("room", name), getattr(state.room, name), scale * size, lo, hi)
        if bases is None or bases[0].room != state.room:
            bases = [Basis(t, state.room, active) for t in takes]
        step(("recorder", "level_db"), state.level_db, 3.5 * scale, initial - 18, initial + 18)
        if settings.fit_color:
            step(("recorder", "color_db"), state.color_db, 5.5 * scale, -15, 15)
        for chair in active if round_no % 2 == 0 else reversed(active):
            current = next(c for c in state.chairs if c.chair == chair)
            step((chair, "gain_db"), current.gain_db, 4.0 * scale, -10, 10)
            if settings.fit_color:
                step((chair, "color_db"), current.color_db, 5.0 * scale, -12, 12)
    if set(active) == roster:
        state = _center(state)
    # Verify the accelerator against the ordinary dry-player path.
    final = cost(state)
    if not np.isclose(best, final, atol=2e-6, rtol=3e-5):
        raise ValueError(f"Cached and native costs disagree ({best} vs {final})")
    return FitResult(state, baseline, settings, first, final, evaluations, trace, q25, weight)


def fit(take, target, *, settings=None):
    """Fit one passage. Pass only a training take and its matching audio."""
    return fit_many([(take, target)], settings=settings)
