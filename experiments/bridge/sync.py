"""Cross-check a spectral path with a wider reverse path and local time shams."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.performances.warp import FPS, align, path, reduce_frames, unit


def transpose(y, semitones):
    """Shift the pitch and onset bins without wrapping the ends of the register."""
    if type(semitones) is not int or abs(semitones) > 12 or y.ndim != 2 or y.shape[1] != 228:
        raise ValueError("Invalid spectral layout or transposition")
    if not semitones:
        return y
    out = np.zeros_like(y)
    i = np.arange(108)
    valid = i[(i + semitones >= 0) & (i + semitones < 108)]
    for off in (0, 120):
        out[:, off + valid + semitones] = y[:, off + valid]
    out[:, 108:120] = np.roll(y[:, 108:120], semitones, axis=1)
    return unit(out)


def relation(x, y):
    """Choose one small recording-wide register offset by contrast with shifted audio."""
    a, b = reduce_frames(x, FPS // 5), reduce_frames(y, FPS // 5)
    scores = {}
    for step in (0, -1, 1):
        option = transpose(b, step)
        i, j = path(a, option).T
        hits = (a[i] * option[j]).sum(1)
        sham = np.mean(
            [(a[i] * option[(j + k) % len(b)]).sum(1) for k in (-32, -18, 18, 32)], axis=0
        )
        scores[step] = float(np.mean(hits - sham))
    best = max(scores, key=scores.get)
    return (best if scores[best] - scores[0] > 0.04 else 0), scores


@dataclass(frozen=True)
class Match:
    left: np.ndarray
    right: np.ndarray
    trust: np.ndarray
    transpose_right: int
    accepted: bool

    def reversed(self):
        return Match(self.right, self.left, self.trust, -self.transpose_right, self.accepted)

    def coordinates(self, t):
        """Return finite positions with exactly zero support outside the common span."""
        y = np.interp(t, self.left, self.right)
        w = np.interp(t, self.left, self.trust, left=0, right=0)
        if not self.accepted:
            w = np.zeros_like(w)
        return y, w


def synchronize(x, y):
    if min(len(x), len(y)) < 6 * FPS:
        raise ValueError("Need longer recordings to assess local agreement")
    shift, register = relation(x, y)
    y = transpose(y, shift)
    first = align(x, y)
    # Reverse time, emphasize onsets and allow three times as much
    # freedom around an independently computed coarse alignment.
    weights = np.repeat([0.9, 0.55, 2.1], [108, 12, 108]).astype(np.float32)
    xx, yy = unit(x[::-1] * weights), unit(y[::-1] * weights)
    rough = path(reduce_frames(xx, 6), reduce_frames(yy, 6))
    mid = np.interp(np.arange(len(xx)), rough[:, 0] * 6, rough[:, 1] * 6)
    route = path(xx, yy, mid, radius=135)
    a, b = route[::-1].T
    right = (len(y) - 1 - b) / FPS
    left = (len(x) - 1 - a) / FPS
    disagreement = abs(np.interp(first.left, left, right) - first.right)
    a, b = np.rint(first.left * FPS).astype(int), np.rint(first.right * FPS).astype(int)

    # A pitch held for seconds can agree with many alignments. Compare
    # the path with its strongest local competitor, not just distant shifts.
    def smooth(signal):
        return gaussian_filter1d(signal, 14, mode="nearest")

    best = np.maximum.reduce(
        [smooth((x[a] * y[(b + i) % len(y)]).sum(1)) for i in (-75, -31, -14, 14, 31, 75)]
    )
    margin = smooth(first.similarity) - best
    reliable = smooth(np.exp(-0.5 * (disagreement / 0.16) ** 2))
    trust = reliable * np.clip((margin - 0.024) / 0.14, 0.0, 1.0)
    trust = np.where((trust >= 0.20) & (disagreement < 0.38), trust, 0.0)
    nonzero = float(np.mean(trust > 0))
    stats = first.summary()
    accepted = stats["mean_similarity"] >= 0.55 and stats["gain"] >= 0.14 and nonzero > 0.4
    stats.update(
        accepted=bool(accepted),
        transpose_right=shift,
        coarse_contrast=register,
        covered_knot_fraction=nonzero,
        rejected_seconds=float(np.sum(np.diff(first.left) * (trust[:-1] == 0))),
        path_error_seconds=np.percentile(disagreement, [50, 90, 95, 99, 100]).tolist(),
        local_margin=np.percentile(margin, [5, 50, 95]).tolist(),
    )
    if not accepted:
        trust = np.zeros_like(trust)
    return Match(first.left, first.right, trust, shift, bool(accepted)), stats
