"""Conservative alternatives to committing every inferred pulse correction."""

from dataclasses import replace

import numpy as np

from experiments.conductor import Clock


def _pickup(clock, old, onset):
    """Round a newly found lead-in to the meter's natural subdivision."""
    numerator, denominator = clock.meters[0]
    compound = numerator >= 6 and numerator % 3 == 0
    step = 4 / denominator if compound else min(1.0, 4 / denominator) / 2
    raw = float(-old.position(onset))
    duration = round(raw / step) * step
    if not 0 < duration < 4 * numerator / denominator or abs(raw - duration) > 0.45 * step:
        return clock, None
    if abs(duration - clock.pickup) < 1.0e-7:
        return clock, None
    shift = duration - clock.pickup

    # Change only the lead-in. Downbeats retain their physical positions.
    def amended(q):
        return np.where(q < clock.pickup, q * duration / clock.pickup, q + shift)

    new = replace(
        clock, quarters=amended(clock.quarters), bars=amended(clock.bars), pickup=duration
    )
    return new, {"raw": raw, "old": clock.pickup, "new": duration, "step": step}


def _sustained(old, repaired, report):
    """Admit whole-bar changes without extending dubious gaps.

    Cues for a one-beat offset, meter change or redistributed silence
    interact. In those cases retain the complete original phrase here,
    letting the less conservative reader present its own alternative.
    """
    retained, skipped = [], []
    bars = list(old.meters)
    offset = 0
    for s in report["sections"]:
        unit = s["unit_quarters"]
        n, d = meter = tuple(s["meter"])
        width = 4 * n / d
        for e in s["edits"]:
            delta = (e["new_count"] - e["old_count"]) * unit
            count = round(delta / width)
            if (
                e["review"]
                or abs(count * width - delta) > 1e-6
                or s["initial_phase"]
                or "distributed" in e
                or not count
            ):
                skipped.append(e)
                continue
            left, right = e["start"], e["stop"]
            change = (repaired.position(right) - repaired.position(left)) - (
                old.position(right) - old.position(left)
            )
            if abs(float(change) - delta) > 1.0e-6:
                skipped.append(e)
                continue
            kept = retained[-1]["stop"] if retained else -np.inf
            if left < kept - 1e-7:
                raise ValueError("Overlapping clock decisions")
            first = s["first_bar"] + offset
            stop = s["past_bar"] + offset
            if stop - first + count < 1:
                skipped.append(e)
                continue
            bars[first:stop] = [meter] * (stop - first + count)
            offset += count
            retained.append(e)
    candidate = old
    if retained:
        # Preserve internal knots of each accepted warp. No correction
        # can move either side of an unselected pause in seconds.
        extra = []
        for e in retained:
            a, b = e["start"], e["stop"]
            extra.extend([a, b])
            extra.extend(repaired.times[(repaired.times > a) & (repaired.times < b)])
        t = np.unique(np.r_[old.times, extra])
        q = old.position(t)
        for e in retained:
            a, b = e["start"], e["stop"]
            f = np.clip(t, a, b)
            q += repaired.position(f) - repaired.position(a) - old.position(f) + old.position(a)
        widths = [4 * n / d for n, d in bars]
        if old.pickup:
            widths[0] = old.pickup
        edges = np.r_[0.0, np.cumsum(widths)]
        if abs(q[-1] - edges[-1]) > 1.0e-5:
            raise ValueError("Clock correction and bar counts disagree")
        q[-1] = edges[-1]
        keep = np.r_[True, np.diff(t) > 1.0e-7]
        keep[-1] = True
        if len(keep) > 2 and t[-1] - t[-2] < 1.0e-7:
            keep[-2] = False
        candidate = Clock(t[keep], q[keep], edges, tuple(bars), old.pickup, source="sustained-rate")
    opening = report.get("opening")
    if opening and not old.pickup:
        duration = float(opening["quarters"])
        onset = float(opening["seconds"])
        if 0 < duration < old.bars[1] and onset < candidate.times[0]:
            candidate = replace(
                candidate,
                times=np.r_[onset, candidate.times],
                quarters=np.r_[0.0, duration + candidate.quarters],
                bars=np.r_[0.0, duration + candidate.bars],
                meters=(candidate.meters[0],) + candidate.meters,
                pickup=duration,
            )
    return candidate, retained, skipped


def choose(old, proposal, report, *, restrict=False, subdivision=False):
    """Return one of four explicit policies on the same proposed edits."""
    if restrict:
        result, retained, deferred = _sustained(old, proposal, report)
    else:
        result = proposal
        retained = [e for section in report["sections"] for e in section["edits"]]
        deferred = []
    change = None
    if subdivision and report.get("opening") and result.pickup and not old.pickup:
        result, change = _pickup(result, old, report["opening"]["seconds"])
    return result, {
        "restrict": restrict,
        "subdivision": subdivision,
        "pickup_change": change,
        "accepted": retained,
        "deferred": deferred,
    }
