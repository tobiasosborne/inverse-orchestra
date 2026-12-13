"""A shared delay trajectory estimated from simultaneous onset phases."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from experiments.subdivision.rhythm import density, pulses


@dataclass(frozen=True)
class Phases:
    centers: np.ndarray
    lags: np.ndarray

    def times(self, score):
        """Keep both ends and every bar label while allowing local tempo to breathe."""
        ticks, times = np.array(score.clock).T
        x = np.r_[0, self.centers, ticks[-1]]
        y = np.r_[0, self.lags, 0]
        if (
            len(self.centers) != len(self.lags)
            or not np.isfinite(x + y).all()
            or np.any(np.diff(x) <= 0)
        ):
            raise ValueError("Phase shifts must be finite and ordered inside the reading")
        # A partial pulse near an edge cannot move faster than its own clock.
        edges = score.time(x)
        delta = np.diff(edges)
        for i in range(1, len(x) - 1):
            bound = 0.45 * delta[i - 1]
            y[i] = np.clip(y[i], y[i - 1] - bound, y[i - 1] + bound)
        for i in reversed(range(1, len(x) - 1)):
            bound = 0.45 * delta[i]
            y[i] = np.clip(y[i], y[i + 1] - bound, y[i + 1] + bound)
        moved = times + np.interp(times, edges, y)
        if np.any(np.diff(moved) <= 0):
            raise ValueError("Phase model broke monotonicity")
        return tuple(zip(ticks.astype(int).tolist(), moved.tolist(), strict=True))


def transported(score, other, match, centers, width):
    """Estimate a phase only. Never copy the other score's cumulative position."""
    x = score.time(centers)
    t, weight = match.coordinates(x)
    ticks, seconds = np.array(other.clock).T
    pos = np.interp(t, seconds, ticks)
    cells = list(pulses(other))
    edges = np.array([p.start for p in cells] + [cells[-1].end])
    index = np.searchsorted(edges[1:], pos, side="right").clip(0, len(cells) - 1)
    base = np.array([p.start for p in cells])[index]
    unit = np.array([p.width for p in cells])[index]
    d = (pos - base) / unit
    # Positive here means that a corresponding centre in the peer is later.
    shift = 0.5 - d
    ok = (unit == width) & (np.diff(edges)[index] == width) & (t >= seconds[0]) & (t <= seconds[-1])
    weight = weight * ok * (abs(shift) < 0.32)
    return shift, weight


def best_path(emission, change):
    """Minimum-cost lag path. Unlike a phase-only search, discourage rapid reversals."""
    n, m = emission.shape
    if not n or not m or change.shape != (m, m) or not np.isfinite(emission).all():
        raise ValueError("Invalid clock state costs")
    path = np.empty(n, int)
    values = emission[0]
    back = np.empty((n, m), int)
    for i in range(1, n):
        options = values[:, None] + change
        back[i] = options.argmin(axis=0)
        values = options.min(axis=0) + emission[i]
    path[-1] = np.argmin(values)
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def estimate(score, *, peer=None, tempo_smoothing=1.0, use_attacks=True):
    """Infer conductor phase for each denominator pulse, marginalizing over grid density.

    Shared evidence comes from the actual attack times. A group of ten
    simultaneous votes has the influence of a little over three attacks.
    Whole-beat errors cannot be corrected by this model.
    """
    cells = list(pulses(score))
    edges = np.array([p.start for p in cells] + [cells[-1].end])
    width = np.array([p.width for p in cells])
    centers = (edges[:-1] + edges[1:]) / 2
    periods = np.diff(score.time(edges))
    offsets = np.linspace(-0.2, 0.2, 21)
    # A shift has a cost both in real time and as a fraction of a pulse.
    penalties = (periods[:, None] * offsets / 0.125) ** 2 + (offsets / 0.25) ** 2
    stretched = penalties * 0.52
    if use_attacks and score.notes:
        times = np.array([a.start for _, a in score.rows()])
        order = np.sort(times)
        multiplicity = np.searchsorted(order, times + 0.040) - np.searchsorted(order, times - 0.040)
        confidence = np.array([a.confidence * a.affinity for _, a in score.rows()])
        weights = (0.65 + 0.55 * np.sqrt(confidence)) / np.sqrt(multiplicity)
        ticks, seconds = np.array(score.clock).T
        pos = np.interp(times, seconds, ticks)
        ix = np.searchsorted(edges[1:], pos, side="right").clip(0, len(cells) - 1)
        phase = (pos - edges[ix]) / width[ix]
        spread = np.clip(0.032 / periods[ix], 0.032, 0.11)
        # Within each displacement try common integer numbers of arrivals.
        # Compare densities, including their normalization, so fine grids do
        # not win merely by offering more places to land.
        alternatives = []
        for count, prior in [(1, 0.18), (2, 0.31), (3, 0.19), (4, 0.20), (6, 0.07), (8, 0.05)]:
            likelihood = density(phase[:, None] - offsets, spread[:, None], count)
            sums = np.stack(
                [np.bincount(ix, weights * v, minlength=len(cells)) for v in likelihood.T], axis=1
            )
            alternatives.append(np.log(prior) + sums)
        stretched -= logsumexp(alternatives, axis=0)
    if peer is not None:
        shift, strength = transported(score, *peer, centers, width)
        stretched += strength[:, None] * np.minimum(
            4.0, 0.5 * ((offsets - shift[:, None]) / 0.073) ** 2
        )
    if not 0 <= tempo_smoothing < np.inf:
        raise ValueError("A finite smoothing weight is required")
    jump = offsets[:, None] - offsets[None, :]
    transition = tempo_smoothing * np.minimum(5.0, 0.5 * (jump / 0.059) ** 2)
    path = best_path(stretched, transition)
    lags = offsets[path] * periods
    lags[width != np.diff(edges)] = 0
    return Phases(centers, np.clip(lags, -0.145, 0.145))
