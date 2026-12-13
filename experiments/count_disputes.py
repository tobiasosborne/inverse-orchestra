"""Find changes of relative bar count in two independently notated recordings."""

from dataclasses import dataclass
from itertools import groupby, pairwise

import numpy as np


@dataclass(frozen=True)
class Pages:
    edges: np.ndarray
    labels: tuple[int, ...]
    meters: tuple[tuple[int, int], ...]

    @classmethod
    def from_score(cls, score):
        ticks = [bar.start for bar in score.bars] + [score.bars[-1].stop]
        labels = tuple(range(int(not score.bars[0].short), len(ticks) - int(score.bars[0].short)))
        return cls(score.time(ticks), labels, tuple(b.meter for b in score.bars))

    def __post_init__(self):
        if (
            len(self.labels) != len(self.meters)
            or len(self.edges) != len(self.labels) + 1
            or not self.labels
            or not np.isfinite(self.edges).all()
            or np.any(np.diff(self.edges) <= 0)
        ):
            raise ValueError("Invalid bar boundaries")

    def index(self, times):
        return np.interp(times, self.edges, np.arange(len(self.edges)), left=np.nan, right=np.nan)


def compare(left, right, match, *, window=6, minimum=0.5):
    """Review only well supported windows. Never bridge a low-coverage gap silently.

    Measure elapsed time on the first recording's axis. Use uniform time
    samples so a slowly advancing alignment cannot cast extra votes.
    """
    if not (window >= 1 and np.isfinite(window) and 0 < minimum <= 1):
        raise ValueError("Invalid review interval")
    samples = np.arange(0.025, match.left[-1], 0.05)
    if not len(samples):
        raise ValueError("Missing time overlap")
    peers, trust = match.coordinates(samples)
    x, y = left.index(samples), right.index(peers)
    both = np.isfinite(x + y) & (x < len(left.labels)) & (y < len(right.labels))
    good = (trust >= 0.20) & both
    delta = x - y
    blocks = []
    for j in range(int(samples[-1] // window) + 1):
        lo, hi = j * window, min(float(match.left[-1]), (j + 1) * window)
        a, b = np.searchsorted(samples, [lo, hi])
        active = a + np.flatnonzero(good[a:b])
        block = {
            "start": float(lo),
            "end": float(hi),
            "coverage": len(active) / max(1, int(b - a)),
            "shift": None,
        }
        if block["coverage"] >= minimum and hi - lo >= window / 2:
            mid = active[len(active) // 2]
            d = delta[active]
            offset = float(np.median(d))
            residual = float(np.quantile(abs(d - round(offset)), 0.75))
            i, k = int(x[mid]), int(y[mid])
            block.update(
                left=left.labels[i],
                right=right.labels[k],
                seconds=[float(samples[mid]), float(peers[mid])],
                difference=offset,
                spread=float(np.quantile(d, 0.9) - np.quantile(d, 0.1)),
                same_meter=all(left.meters[int(x[u])] == right.meters[int(y[u])] for u in active),
            )
            if residual <= 0.20 and block["same_meter"]:
                block["shift"] = round(offset)
        blocks.append(block)
    stable = []
    for key, rows in groupby(enumerate(blocks), key=lambda p: p[1]["shift"]):
        run = list(rows)
        if key is not None and len(run) >= 2:
            stable.append({"from": run[0][0], "through": run[-1][0], "offset": int(key)})
    changes = []
    for a, b in pairwise(stable):
        if a["offset"] != b["offset"]:
            changes.append(
                {
                    "from": a["through"],
                    "through": b["from"],
                    "change": b["offset"] - a["offset"],
                    "skipped": b["from"] - a["through"] - 1,
                }
            )
    return {
        "accepted": match.accepted,
        "seconds": list(map(float, (match.left[-1], match.right[-1]))),
        "coverage": float(good.mean()),
        "blocks": blocks,
        "stable": stable,
        "changes": changes,
    }
