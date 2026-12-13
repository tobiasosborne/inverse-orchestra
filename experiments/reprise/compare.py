"""One-to-one correspondence between the written attacks of two inferred returns."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .structure import Pair


def _match(left, right, tolerance):
    """Match as many equal pitches as possible, then minimize fractional onset lag."""
    a, b = defaultdict(list), defaultdict(list)
    for pitch, phase, attack in left:
        a[pitch].append((phase, attack))
    for pitch, phase, attack in right:
        b[pitch].append((phase, attack))
    matches = []
    for pitch in sorted(a.keys() & b.keys()):
        first, second = sorted(a[pitch]), sorted(b[pitch])
        x = np.array([t for t, _ in first])
        y = np.array([t for t, _ in second])
        lag = np.abs(x[:, None] - y[None, :])
        mask = lag <= tolerance + 1e-10
        penalty = 1 + tolerance * min(lag.shape)
        i, j = linear_sum_assignment(np.where(mask, lag, penalty))
        for u, v in zip(i, j, strict=True):
            if mask[u, v]:
                matches.append([first[u][1], second[v][1]])
    return matches


def align(score, pair: Pair, *, tolerance=1 / 24):
    """Return all attacks once for each bar pair, including rejected bars.

    Use the original score's zero-based bar indices and attack IDs. Changing
    the inferred desk, section, articulation or duration cannot change a
    pairing at fixed pitch and onset. Unconfirmed pairs are visible for review.
    """
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 0.5:
        raise ValueError("Phase tolerance must be between zero and half a bar")
    if (
        pair.first < 0
        or pair.length <= 0
        or len(pair.common) != pair.length
        or pair.end > len(score.bars)
    ):
        raise ValueError("Invalid pair for this score")
    start = score.bars[pair.first].start
    stop = score.bars[pair.end - 1].stop
    bars = defaultdict(list)
    times = {}
    for n, a in score.rows():
        if start <= n.start < stop:
            i, offset = score.locate(n.start)
            bar = score.bars[i]
            bars[i].append((a.pitch, offset / (bar.stop - bar.start), n.attack))
            times[n.attack] = n.start
    output = []
    for i, confirmed in enumerate(pair.common, pair.first):
        j = i + pair.length
        matches = _match(bars[i], bars[j], tolerance)
        used = {key for row in matches for key in row}
        remainder = [
            [k for _, _, k in sorted(bars[b], key=lambda t: (t[1], t[2])) if k not in used]
            for b in (i, j)
        ]
        output.append(
            {
                "left": i,
                "right": j,
                "confirmed": confirmed,
                "matches": sorted(matches, key=lambda e: (times[e[0]], e[0])),
                "only_left": remainder[0],
                "only_right": remainder[1],
            }
        )
    return output


def agreement(score, comparisons):
    """Agreement over paired bars, without treating either occurrence as truth."""
    notes = {n.attack: n for n in score.notes}
    left = right = 0
    same = defaultdict(int)
    for row in comparisons:
        if not row["confirmed"]:
            continue
        left += len(row["matches"]) + len(row["only_left"])
        right += len(row["matches"]) + len(row["only_right"])
        for i, j in row["matches"]:
            a, b = score.attacks[i], score.attacks[j]
            n, m = notes[i], notes[j]
            same["pitch"] += 1
            same["section"] += int(a.part == b.part)
            same["chair"] += int(a.chair == b.chair)
            same["written"] += int(
                a.chair == b.chair
                and score.locate(n.start)[1] == score.locate(m.start)[1]
                and n.stop - n.start == m.stop - m.start
            )
    return {
        "first_attacks": left,
        "second_attacks": right,
        "paired_bars": sum(r["confirmed"] for r in comparisons),
        "pairs": {k: same[k] for k in ("pitch", "section", "chair", "written")},
        "agreement": {
            k: 2 * count / (left + right) if left + right else None for k, count in same.items()
        },
    }
