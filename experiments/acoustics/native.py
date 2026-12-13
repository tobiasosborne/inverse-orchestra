"""Unaccelerated control search for checking the linear chair approximation."""

from dataclasses import replace

import numpy as np

from .profile import ChairTone, Profile
from .search import FitResult, Search, _center, _chairs, _criterion, _move, _prior
from .stage import mix


def _schedule(order, initial, scale, settings):
    if settings.fit_room:
        yield ("room", "seating"), None, 0.0, 0.0
        yield ("room", "hall_width"), 0.30 * scale, 0.28, 1.35
        yield ("room", "wet"), 0.19 * scale, 0.02, 0.85
        yield ("room", "rt60_mid_s"), 0.80 * scale, 0.45, 3.8
        yield ("room", "early_level"), 0.16 * scale, 0.0, 0.72
    yield ("recorder", "level_db"), 3.5 * scale, initial - 18, initial + 18
    if settings.fit_color:
        yield ("recorder", "color_db"), 5.5 * scale, -15.0, 15.0
    for chair in order:
        yield (chair, "gain_db"), 4.0 * scale, -10.0, 10.0
        if settings.fit_color:
            yield (chair, "color_db"), 5.0 * scale, -12.0, 12.0


def fit_reference(pairs, *, settings=None):
    """Run the same step schedule by re-rendering every player for every trial.

    Use this independent control when the final cached/native cost check
    raises. The fourth-root power comparison can amplify rounding in quiet
    bins even when the signal difference has negligible energy.
    """
    settings = settings or Search()
    data = [(t, _criterion(t, x)) for t, x in pairs]
    if not data:
        raise ValueError("Expected at least one aligned training pair")
    names, all_names = _chairs([t for t, _ in data], settings.max_chairs)
    gains = []
    coherence = []
    for take, check in data:
        y = check.channels(mix(take))
        energy = np.sum(y * y, dtype=np.float64)
        if not energy > 1e-14:
            raise ValueError("Degenerate rendered passage")
        gains.append(10 * np.log10(check.energy / energy))
        coherence.extend(check.coherence(y, take.sample_rate))
    q25 = float(np.quantile(coherence, 0.25)) if coherence else 0.0
    weight = {
        "signed": 1.0,
        "spectral": 0.0,
        "hybrid": 0.22,
        "guarded": 0.01 + 0.21 * max(0.0, q25),
    }[settings.objective]
    initial = float(np.clip(np.mean(gains), -48, 48))
    baseline = Profile(level_db=initial)
    state = replace(baseline, chairs=tuple(ChairTone(k) for k in names))
    evaluations = 0

    def cost(profile):
        nonlocal evaluations
        evaluations += 1
        total = 0.0
        for take, check in data:
            metrics = check.measure(mix(take, profile))
            total += (
                metrics.nmse
                if settings.objective == "signed"
                else weight * metrics.signed + (1 - weight) * metrics.spectral
            )
        gauge = _center(profile) if set(names) == all_names else profile
        return total / len(data) + settings.penalty * _prior(gauge)

    first = best = cost(state)
    trace = []
    for j in range(settings.rounds):
        order = names if j % 2 == 0 else names[::-1]
        for path, step, lo, hi in _schedule(order, initial, 0.59**j, settings):
            owners = {v.chair: v for v in state.chairs}
            owners.update(room=state.room, recorder=state)
            old = getattr(owners[path[0]], path[1])
            if step is None:
                choices = ["american" if old == "european" else "european"]
            else:
                choices = [float(np.clip(old + d, lo, hi)) for d in (-step, step)]
            rec = {"round": j, "control": list(path), "from": old, "trials": [], "chosen": old}
            previous = state
            for value in choices:
                if value == old:
                    continue
                attempt = _move(previous, path, value)
                z = cost(attempt)
                rec["trials"].append([value, z])
                if z < best - 1.0e-9:
                    state, best = attempt, z
                    rec["chosen"] = value
            rec["cost"] = best
            trace.append(rec)
    if set(names) == all_names:
        state = _center(state)
    final = cost(state)
    if abs(final - best) > 2.0e-6:
        raise ValueError("Centering active controls changed the native cost")
    return FitResult(state, baseline, settings, first, final, evaluations, trace, q25, weight)
