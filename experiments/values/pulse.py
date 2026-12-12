"""Local pulse subdivision, leaving the conductor's clock intact."""

from collections import defaultdict

import numpy as np

from symphony.score import PPQ


def subdivision(score, move=True):
    """Test triplets against the straight grid in a sliding, ten-quarter window.

    Measure phase concentration at three and six subdivisions per quarter.
    Straight eighths tie six against four when perfectly aligned, so discount
    the faster projection less for timing jitter. A lone triplet-like onset
    amid straight notes is insufficient to change the reading.
    """
    starts = np.array([n.start for n in score.notes], int)
    attacks = [a for _, a in score.rows()]
    t = np.array([a.start for a in attacks])
    x, y = np.array(score.clock).T
    pos = np.interp(t, y, x)
    bars = score.bars
    index = np.searchsorted([b.stop for b in bars], pos, side="right").clip(max=len(bars) - 1)
    origin = np.array([bars[0].stop - bars[0].full] + [b.start for b in bars[1:]])[index]
    # Limit the vote of an orchestrated chord. Each distinct entry carries
    # roughly one vote, regardless of the number of doubling players.
    order = np.argsort(t)
    left = np.searchsorted(t[order], t - 0.04)
    right = np.searchsorted(t[order], t + 0.04)
    weight = np.array([0.3 + a.confidence for a in attacks]) / (right - left)
    angles = 2 * np.pi * (pos - origin)[:, None] * [3, 6, 4, 2, 0] / PPQ
    votes = np.cos(angles) * weight[:, None]
    prefix = np.vstack((np.zeros(5), np.cumsum(votes[order], axis=0)))
    left = np.searchsorted(pos[order], pos - 5 * PPQ)
    right = np.searchsorted(pos[order], pos + 5 * PPQ)
    phase = (prefix[right] - prefix[left]) / np.maximum(6, prefix[right, 4:] - prefix[left, 4:])
    support = (phase[:, :2] - phase[:, 2:3]) + [0, 0.12]
    best = np.where(phase[:, 0] >= phase[:, 1] - 0.03, 0, 1)
    focus = phase[np.arange(len(phase)), best]
    active = (support[np.arange(len(phase)), best] > 0.16) & (focus > 0.27) & (focus > phase[:, 3])
    unit = np.where(best == 0, PPQ // 3, PPQ // 6)
    if move:
        rounded = origin + np.rint((pos - origin) / unit).astype(int) * unit
        drift = abs(np.interp(rounded, x, y) - t)
        ok = active & (rounded >= 0) & (rounded < x[-1]) & (drift <= 0.095)
        chosen = np.where(ok, rounded, starts)
        # Never merge repetitions in the same chair.
        lines = defaultdict(list)
        for i, a in enumerate(attacks):
            lines[a.chair, a.pitch].append(i)
        for rows in lines.values():
            rows.sort(key=starts.__getitem__)
            if np.any(np.diff(chosen[rows]) <= 0):
                chosen[rows] = starts[rows]
    else:
        chosen = starts
    return chosen, np.where(active, unit, 0)
