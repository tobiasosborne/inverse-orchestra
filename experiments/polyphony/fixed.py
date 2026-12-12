"""A duration-only probe on a pre-existing, immutable set of attacks."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import replace
from math import isfinite

from orchestra.parts import NTRAIN
from symphony.score import Attack

from .select import Proposals


def retime_holds(attacks, offers: Proposals, *, tolerance=0.035) -> tuple[Attack, ...]:
    """Transfer duration ratios to nearby attacks. Keep all other fields and row order.

    Offer source IDs belong to a separate proposal set. Use one-to-one
    nearest onset matching within each concert pitch instead. Coincident
    sections share the matched proposal, each using its own hold estimate.
    """
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a nonnegative tolerance in seconds")
    if offers.starts is None or offers.ends is None:
        raise ValueError("Duration transfer requires calibrated proposal intervals")
    result = list(attacks)
    groups = defaultdict(list)
    for i, attack in enumerate(result):
        if attack.part < NTRAIN:
            groups[attack.pitch, attack.start].append(i)
    by_pitch = defaultdict(list)
    for j, (start, _, pitch) in enumerate(offers.meta[:, :3]):
        by_pitch[int(pitch)].append((float(start), j))
    for rows in by_pitch.values():
        rows.sort()
    candidates = []
    for pitch, start in groups:
        rows = by_pitch[pitch]
        lo = bisect_left(rows, (start - tolerance, -1))
        hi = bisect_right(rows, (start + tolerance, len(offers.meta)))
        for time, j in rows[lo:hi]:
            candidates.append((abs(start - time), -offers.support[j], pitch, start, j))
    used = set()
    for _, _, pitch, start, j in sorted(candidates):
        if j in used or (pitch, start) not in groups:
            continue
        raw = offers.meta[j, 1] - offers.meta[j, 0]
        if not raw > 0:
            raise ValueError("Nonpositive raw duration")
        used.add(j)
        for i in groups.pop((pitch, start)):
            attack = result[i]
            ratio = float((offers.ends[j, attack.part] - offers.starts[j]) / raw)
            if not isfinite(ratio) or ratio <= 0:
                raise ValueError("Invalid duration ratio")
            hold = (attack.end - attack.start) * ratio
            result[i] = replace(attack, end=attack.start + hold)
    return tuple(result)
