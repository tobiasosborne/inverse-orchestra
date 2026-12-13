"""Estimate a prevailing signature and count secondary accents within bars."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from ..bars import Edge, partition
from ..follow import Path, Policy
from .recurrence import accent_transfer

METERS = (2, 3, 4, 5, 6)


@dataclass
class Meter:
    path: Path
    main: int
    score: float
    edges: list


def evidence(e, frames):
    def peak(x):
        return maximum_filter1d(x, 5)[frames]

    auditory = (
        1.9 * peak(e.harmony) + 0.75 * peak(e.bass) + 0.48 * peak(e.onset) + 0.45 * peak(e.release)
    )
    phrase = 0.55 * peak(e.phrase) + 0.30 * peak(e.velocity) + 0.20 * peak(e.solo)
    change = auditory + phrase + 2.2 * peak(e.down)
    return 1.2 * (change - 0.36 * change.mean() - 1.02)


def prevailing(heavy):
    # Test recurrence at one and two bars. The finite-width prior resolves
    # weak aliases (especially 2 versus 4) without fixing a bar count.
    z = heavy - heavy.mean()
    strength = [
        (z[k:] @ z[:-k] + 0.35 * (z[2 * k :] @ z[: -2 * k])) / max(1, z @ z) for k in METERS
    ]
    x = np.array(strength) + np.array([-0.10, 0.0, 0.10, -0.25, -0.30])
    return METERS[int(x.argmax())]


def strength(heavy, main):
    """Measure recurring support for an accent halfway through a bar."""
    if main % 2:
        return np.zeros(len(heavy))
    lag = main // 2
    z = heavy - heavy.mean()
    product = np.r_[np.zeros(lag), z[lag:] * z[:-lag]]
    kernel = np.ones(min(31, len(product)))
    cov = np.convolve(product, kernel, "same")
    energy = np.convolve(z * z, kernel, "same")
    return np.clip(cov / np.maximum(energy, 0.05) / 0.55, 0, 1)


def options(heavy, main, persistence, secondary):
    n = len(heavy)
    edges = []
    split = strength(heavy, main) if secondary else np.zeros(n)
    for i in range(n):
        for k, m in enumerate(METERS):
            j = i + m
            score = heavy[i] - 0.24 * (m == 2) - 0.45 * (m == 5) - 0.55 * (m == 6)
            if secondary and m in (4, 6) and i + m // 2 < n:
                score += (0.22 + 0.33 * split[i]) * heavy[i + m // 2]
            if m != main:
                score -= persistence * (1 + 4 * split[i] * (m * 2 == main))
            if j < n + 3:
                edges.append(Edge(i, min(j, n), k, float(score - 0.35 * max(0, j - n))))
            if not i:
                for span in range(1, min(n, m)):
                    edges.append(Edge(0, span, k, -0.58 - 0.18 * span, partial=True))
    return edges


def group(e, frames, persistence=0.12, switch=1.25, secondary=True, counts=None, relations=()):
    heavy = evidence(e, frames)
    if relations:
        heavy = accent_transfer(heavy, counts, relations, frames)
    main = prevailing(heavy)
    selected, down, value = partition(
        options(heavy, main, persistence, secondary), len(frames), len(METERS), switch
    )
    sizes = []
    phases = []
    report = []
    for edge in selected:
        m = METERS[edge.meter]
        length = edge.right - edge.left
        start = m - length if edge.partial else 0
        sizes.extend([m] * length)
        phases.extend(range(start, start + length))
        report.append(
            {
                "frame": int(frames[edge.left]),
                "count": m,
                "edge_mass": edge.posterior,
                "downbeat_mass": float(down[edge.left]),
                "pickup": edge.partial,
            }
        )
    path = Path(
        frames, np.array(sizes), np.array(phases), value, np.zeros(len(frames), bool), Policy()
    )
    return Meter(path, main, value, report)
