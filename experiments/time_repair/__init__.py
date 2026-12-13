"""Repair performed pulse counts while preserving the acoustic observation ledger."""

from itertools import groupby

import numpy as np
from scipy.ndimage import maximum_filter1d

from experiments.conductor import Clock

from .lattice import STEPS, corroboration, solve
from .signals import emission, evidence_margin, measure


def _opening(clock, cues, unit, width, n, active):
    initial = np.full(width, -np.inf)
    initial[0] = 0
    if not active or clock.pickup or n < width * 5:
        return initial
    first = clock.position(cues.notes[0, 0]) / unit
    if abs(first) > 0.32:
        return initial
    count = min(10, n // width)
    at = clock.time(np.arange(count * width) * unit)
    levels = np.interp(at * 50, np.arange(len(cues.down)), maximum_filter1d(cues.down, 5)).reshape(
        count, width
    )
    stable = levels.mean(0)
    for leave in range(1, width):
        if (
            levels[0, leave] > 0.36
            and stable[leave] > 0.48
            and stable[leave] - stable[0] > 0.25
            and levels[0, 0] < 0.52
        ):
            initial[width - leave] = -1.40 - 0.15 * leave
    return initial


def _edits(path, start, unit, clock):
    """Report one constrained counterfactual per contiguous nonidentity run."""
    edits = []
    for changed, items in groupby(
        path.arcs, key=lambda a: np.sign(STEPS[a.state, 1] - STEPS[a.state, 0])
    ):
        group = list(items)
        if not changed:
            continue
        lo, hi = group[0].index, group[-1].end
        pieces = []
        for state, seq in groupby(group, key=lambda a: a.state):
            span = list(seq)
            m, k = map(int, STEPS[state])
            pieces.append({"old_count": m * len(span), "new_count": k * len(span)})
        t0, t1 = clock.time(start + np.array([lo, hi]) * unit)
        margin = path.margin(lo, hi)
        edits.append(
            {
                "start": float(t0),
                "stop": float(t1),
                "old_index": lo,
                "old_count": hi - lo,
                "new_count": sum(p["new_count"] for p in pieces),
                "pieces": pieces,
                "margin": margin,
            }
        )
    return edits


def _vetoes(proposed, path, period, oldpos, long, width, cues, clock, start, unit):
    """Require local tempo support or a single count through a gap.

    Withhold a rate change when the attack pattern and beat detector
    contradict it. An unobserved whole bar is intrinsically ambiguous.
    """
    veto = []
    for edit in proposed:
        left = edit["old_index"]
        right = left + edit["old_count"]
        ratio = edit["new_count"] / edit["old_count"]
        support = corroboration(period, left, right, ratio)
        gap = any(oldpos[k] < right - 0.4 and oldpos[k + 1] > left + 0.4 for k in long)
        edit["tempo_support"] = support
        edit["gap"] = bool(gap)
        steps = [a for a in path.arcs if left <= a.index < right]
        note, beat = evidence_margin(cues, clock, start, unit, left, right, steps)
        edit["note_change"] = note
        edit["beat_change"] = beat
        one = abs(edit["old_count"] - edit["new_count"]) == 1
        timing = 0.30 < support < 2.25
        pause = gap and edit["old_count"] <= width + 2 and one
        contradiction = not one and (note < -0.17 and beat < 0.02 or beat < -0.15 and note < 0.02)
        pre = edit["start"]
        post = edit["stop"]
        heard = np.searchsorted(cues.attack_time, post) - np.searchsorted(cues.attack_time, pre)
        unobserved = (
            not heard and abs(edit["new_count"] - edit["old_count"]) % width == 0 and beat <= 0.0
        )
        if unobserved:
            edit["reason"] = "unobserved whole bars"
        elif contradiction:
            edit["reason"] = "phase conflict"
        elif not (timing or pause):
            edit["reason"] = "no local tempo support"
        if "reason" in edit:
            veto.append(edit)
        edit["review"] = bool(
            edit["margin"] < 1 or pause or note < 0 or beat < 0 or not 0.55 < support < 1.6
        )
    return veto


def _spread(proposed, oldpos, long, times, cues, old_q, new_q, unit):
    """When unmarked rests make the edit location ambiguous, span the gap."""
    start = old_q[0]
    old = len(times) - 1
    for edit in proposed:
        if not edit["gap"] or abs(edit["new_count"] - edit["old_count"]) != 1:
            continue
        left = edit["old_index"]
        right = left + edit["old_count"]
        for k in long:
            a, b = np.rint(oldpos[k : k + 2]).astype(int)
            if not (0 <= a <= left and right <= b <= old and b - a >= 3):
                continue
            i, j = np.searchsorted(old_q, start + np.array([a, b]) * unit)
            if i >= j or j >= len(old_q):
                continue
            if abs((new_q[j] - new_q[i]) - (old_q[j] - old_q[i])) != unit:
                continue
            inner = cues.peaks[0][0]
            if np.any((inner > times[a] + 0.12) & (inner < times[b] - 0.12)):
                continue
            new_q[i : j + 1] = np.interp(old_q[i : j + 1], old_q[[i, j]], new_q[[i, j]])
            edit["distributed"] = list(map(float, times[[a, b]]))
            break


def _run(clock, cues, first, stop):
    """Solve one fixed signature, keeping its left and right clock anchors."""
    meter = clock.meters[first]
    n, d = meter
    unit = min(1.0, 4 / d)
    width = round(4 * n / d / unit)
    old = width * (stop - first)
    start = clock.bars[first]
    times = clock.time(start + np.arange(old + 1) * unit)
    opening = _opening(clock, cues, unit, width, old, first == 0 and stop == len(clock.meters))
    terminal = np.full(width, -1.3 if stop == len(clock.meters) else -np.inf)
    terminal[0] = 0
    reward = emission(cues, clock, start, unit, old, width)
    period = np.diff(times)
    # Reoptimize after locking the original count through rejected spans.
    oldpos = (clock.position(cues.attack_time) - start) / unit
    long = np.flatnonzero(np.diff(oldpos) > 1.65)
    abstained = []
    for _ in range(5):
        path = solve(period, reward, opening, terminal)
        proposed = _edits(path, start, unit, clock)
        veto = _vetoes(proposed, path, period, oldpos, long, width, cues, clock, start, unit)
        if not veto:
            break
        abstained.extend(veto)
        for edit in veto:
            left = edit["old_index"]
            right = left + edit["old_count"]
            for k, (m, _) in enumerate(STEPS[1:], 1):
                reward[max(0, left - m + 1) : right, k] = -np.inf
    else:
        reward[:, 1:] = -np.inf
        path = solve(period, reward, opening, terminal)
        proposed = []
    p = path.arcs[0].phase
    old_q = np.r_[start, start + np.array([a.end for a in path.arcs]) * unit]
    new_q = unit * np.r_[0, np.cumsum([STEPS[a.state, 1] for a in path.arcs])]
    _spread(proposed, oldpos, long, times, cues, old_q, new_q, unit)
    edges = unit * np.arange(width - p, round(new_q[-1] / unit) + 1, width)
    if stop == len(clock.meters) and (not len(edges) or edges[-1] < new_q[-1] - 1e-6):
        edges = np.r_[edges, (edges[-1] + unit * width if len(edges) else (width - p) * unit)]
    original = reward[np.arange(old), 0, np.arange(old) % width].sum()
    # The next-best path with at least one rate change when the best path
    # is the identity. Exclusions from the guard are recorded separately.
    alternate = np.max(path.forward[:, 1:] + path.backward[:, 1:])
    if p:
        offset_margin = path.best - path.backward[0, 0, 0]
    else:
        offset_margin = None
    report = {
        "first_bar": first,
        "past_bar": stop,
        "meter": list(map(int, meter)),
        "unit_quarters": unit,
        "old_count": old,
        "new_count": round(float(new_q[-1] / unit)),
        "initial_phase": p,
        "gain": max(0.0, float(path.best - original)),
        "initial_phase_margin": None if offset_margin is None else float(offset_margin),
        "unchanged_margin": max(0.0, float(path.best - alternate))
        if np.isfinite(alternate) and not proposed
        else None,
        "edits": proposed,
        "abstained": abstained,
    }
    return old_q, new_q, edges, report


def repair(clock, attacks, d):
    """Infer a monotone clock from acoustic events in seconds and 50 Hz logits.

    Attacks are acoustic Attack objects or (start, end, pitch[, line]) rows.
    d supplies two beat logit rows and an optional amplitude envelope.
    Existing meter changes retain their physical times. The chosen written
    unit within a section is fixed. No attacks or detector arrays are edited.
    The report includes constrained-score margins, not probabilities.
    """
    if not isinstance(clock, Clock):
        raise TypeError("Expected a candidate Clock")
    if not isinstance(attacks, np.ndarray):
        attacks = tuple(attacks)
    if not len(attacks):
        return clock, {
            "before": len(clock.meters),
            "after": len(clock.meters),
            "changed": False,
            "sections": [],
            "attacks": 0,
            "review": True,
            "reason": "no observations",
        }
    cues = measure(d, attacks)
    first = int(bool(clock.pickup))
    grid = [0.0]
    meter = []
    old, new = [0.0], [0.0]
    if first:
        old.append(clock.pickup)
        new.append(clock.pickup)
        grid.append(clock.pickup)
        meter.append(clock.meters[0])
    pickup = clock.pickup
    reports = []
    while first < len(clock.meters):
        stop = first + 1
        while stop < len(clock.meters) and clock.meters[stop] == clock.meters[first]:
            stop += 1
        x, y, edges, decision = _run(clock, cues, first, stop)
        if decision["initial_phase"]:
            pickup = float(edges[0])
        reports.append(decision)
        old.extend(x[1:])
        grid.extend(new[-1] + edges)
        new.extend(new[-1] + y[1:])
        meter.extend([clock.meters[first]] * len(edges))
        first = stop
    edited = any(r["edits"] or r["initial_phase"] for r in reports)
    if edited:
        points = np.union1d(clock.quarters, old)
        q = np.interp(points, old, new)
        t = clock.time(points)
        if q[-1] < grid[-1] - 1e-8:
            # Drop only an empty bar newly implied by completion of the
            # trailing partial span. Never crop an attack or its release.
            last_time = np.interp(grid[-2], q, t)
            if (
                len(meter) > 1
                and meter[-1] == meter[-2]
                and last_time >= np.max(cues.notes[:, 1])
                and grid[-2] > pickup
            ):
                grid.pop()
                meter.pop()
                active = q < grid[-1] - 1e-8
                q, t = np.r_[q[active], grid[-1]], np.r_[t[active], last_time]
            else:
                end = t[-1] + (grid[-1] - q[-1]) * np.median(np.diff(t[-6:]) / np.diff(q[-6:]))
                q = np.r_[q, grid[-1]]
                t = np.r_[t, end]
        q[-1] = grid[-1]
        keep = np.r_[True, np.diff(q) > 1e-8]
        keep[-1] = True
        if len(keep) > 2 and q[-1] - q[-2] < 1e-8:
            keep[-2] = False
        q, t = q[keep], t[keep]
        revised = Clock(t, q, np.array(grid), tuple(meter), pickup, source="local-repair")
    else:
        revised = clock
    revised, opening = _pickup(revised, cues)
    review = bool(
        opening
        or any(
            s["initial_phase"] or s["abstained"] or any(item["review"] for item in s["edits"])
            for s in reports
        )
    )
    return revised, {
        "before": len(clock.meters),
        "after": len(revised.meters),
        "changed": bool(edited or opening),
        "review": review,
        "opening": opening,
        "sections": reports,
        "attacks": len(cues.notes),
    }


def _pickup(clock, cues):
    """Recover a missing clipped first measure only from preceding acoustic events."""
    if clock.pickup:
        return clock, None
    n, d = clock.meters[0]
    unit = min(1.0, 4 / d)
    width = 4 * n / d
    actual = clock.position(cues.attack_time)
    before = np.flatnonzero((actual < -0.28 * unit) & (actual > -width + 0.2 * unit))
    if not len(before):
        return clock, None
    onset = before[0]
    raw = -actual[onset]
    count = round(raw * 2 / unit) * unit / 2
    if not 0 < count < width or abs(raw - count) > 0.24 * unit:
        return clock, None
    sound = cues.attack_time[onset]
    support = float(np.interp(sound * 50, np.arange(len(cues.beat)), cues.beat))
    contiguous = raw < 1.6 * unit or np.max(np.diff(np.r_[actual[before], 0.0])) < 1.7 * unit
    if not contiguous or (
        support < 0.60 and len(before) < 2 and cues.attacks[onset] < 1.4 and raw > 1.3 * unit
    ):
        return clock, None
    t = np.r_[sound, clock.times]
    q = np.r_[0.0, clock.quarters + count]
    bars = np.r_[0.0, clock.bars + count]
    return (
        Clock(t, q, bars, (clock.meters[0],) + clock.meters, count, source="local-repair/pickup"),
        {"seconds": float(sound), "quarters": float(count), "beat_support": support},
    )
