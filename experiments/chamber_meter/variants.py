"""Keep notation-scale and phrase-grouping rivals of an acoustic clock."""

from dataclasses import replace

import numpy as np

from experiments.conductor import Clock


def equivalent_meter(clock):
    """Offer quarter-denominator signatures when elapsed bar edges agree."""
    if clock.meters[0] != (2, 2):
        return None
    measures = tuple((4, 4) if m == (2, 2) else m for m in clock.meters)
    return replace(
        clock, meters=measures, score=clock.score + 0.24, source=clock.source + "/quarter-signature"
    )


def pair_bars(clock, evidence):
    """Test a four-quarter reading of repeated two-quarter groups."""
    if clock.pickup or len(clock.meters) < 4 or any(m != (2, 4) for m in clock.meters):
        return None
    dt = np.diff(clock.times) / np.diff(clock.quarters)
    period = float(np.median(dt))
    if not 0.31 <= period <= 0.96:
        return None
    bars = clock.bars[::2]
    q, t = clock.quarters, clock.times
    if bars[-1] < clock.bars[-1]:
        bars = np.r_[bars, bars[-1] + 4]
        q = np.r_[q, bars[-1]]
        t = np.r_[t, clock.time(bars[-1])]

    # The same repeated acoustic half bar can be a written 2/4 measure
    # or the secondary accent in 4/4. Use other accents to compare the
    # alternating positions, while keeping the short reading available.
    candidates = clock.bars[:-1]
    at = evidence.frame(clock.time(candidates))
    inside = evidence.frame(clock.time(candidates + 1))
    midbeat = np.median(evidence.maps[3, inside])
    barbeat = np.median(evidence.maps[3, at])
    if midbeat >= max(0.65, 0.76 * barbeat) and np.median(evidence.maps[4, inside]) < 0.50:
        return None
    on, bass, _, _, _, _, entry, novelty = evidence.maps[:, at]
    structure = 0.28 * on + 0.60 * bass + 0.29 * entry + 0.55 * novelty
    accent = float(structure[::2].mean() - structure[1::2].mean())
    swing = np.log(1.38 / (2 * period))
    advantage = 0.30 + 0.42 * np.clip(swing, -1.0, 0.60) + 1.10 * np.clip(accent, -0.7, 0.7)
    return Clock(
        t,
        q,
        bars,
        ((4, 4),) * (len(bars) - 1),
        score=float(clock.score + advantage),
        source=clock.source + "/paired-bars",
    )
