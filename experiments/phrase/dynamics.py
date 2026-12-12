"""Model the distribution of bow changes and their dependence across a phrase."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from experiments.bow.transitions import TIMES, estimate, fit

# Give the spectral exchange a comparable scale to dB. The loudness term
# remains the dominant source of variation in the joint model.
WEIGHT = np.array([1.0, 0.7, 8.0])[:, None]
DIM = 16


def continuous(index):
    """Reset the phrase state after any intervening ineligible join."""
    return np.r_[False, np.diff(index) == 1] if len(index) else np.empty(0, bool)


def learn(groups):
    """Learn a low-rank gesture covariance and a stable one-join predictor.

    Estimate residuals relative to templates from OTHER tracks. No examples
    from a neighboring time or alternate mix enter the conditioning median.
    """
    residuals = []
    links = []
    for i, (indices, x, y) in enumerate(groups):
        context = fit([(a, b) for k, (_, a, b) in enumerate(groups) if k != i])
        predicted = np.array([estimate(context, v) for v in x])
        measured = gaussian_filter1d(y, 1.4, axis=2)
        diff = (measured - predicted) * WEIGHT
        residuals.append(diff.clip(-14, 14).reshape(len(x), -1))
        links.append(continuous(indices))
    raw = np.vstack(residuals)
    mu = raw.mean(0)
    u, s, vt = np.linalg.svd(raw - mu, full_matrices=False)
    rank = min(DIM, int((s > s[0] * 1e-6).sum()))
    if rank < 1:
        raise ValueError("No gesture variation")
    z = u[:, :rank] * np.sqrt(len(u) - 1)
    basis = vt[:rank] * s[:rank, None] / np.sqrt(len(u) - 1)
    pos = np.flatnonzero(np.concatenate(links))
    if not len(pos):
        raise ValueError("No consecutive transitions")
    prev = z[pos - 1]
    weight = 0.25 * len(pos)
    b = np.linalg.solve(prev.T @ prev + weight * np.eye(rank), prev.T @ z[pos])
    # Fix the marginal covariance at identity so the independent and linked
    # players differ only in how their movements evolve from one join to the next.
    l, sigma, r = np.linalg.svd(b)
    sigma = np.minimum(sigma, 0.75)
    b = (l * sigma) @ r
    innovation = (r.T * np.sqrt(1 - sigma**2)) @ r
    return {
        "mean": mu,
        "basis": basis,
        "carry": b,
        "innovation": innovation,
        "samples": z[np.random.default_rng(744).permutation(len(z))],
        "support": np.array([len(z), len(pos)]),
        "explained": np.array((s[:rank] @ s[:rank]) / (s @ s)),
    }


def variations(model, index, draws=12, seed=421):
    """Paired random realizations, with matched first gestures and random innovations."""
    sample = model["samples"]
    rng = np.random.default_rng(seed)
    iid = sample[rng.integers(len(sample), size=(len(index), draws))]
    phrase = iid.copy()
    for j in np.flatnonzero(continuous(index)):
        phrase[j] = phrase[j - 1] @ model["carry"] + iid[j] @ model["innovation"]
    return iid, phrase


def project(model, center, z, strength=1.0):
    """Express a sampled variation around the local transition estimate."""
    mu = np.asarray(center)
    if not 0 <= strength <= 1.5:
        raise ValueError("Expected variation in [0, 1.5]")
    residual = (model["mean"] + z @ model["basis"]).reshape(-1, 3, len(TIMES)) / WEIGHT
    curves = mu[None] + strength * residual
    curves[:, 0] = curves[:, 0].clip(-18, 6)
    curves[:, 1] = curves[:, 1].clip(-6, 6)
    # Anchor both endpoints. A change of note always moves forward in spectral
    # coordinates, even if an isolated bow noise disturbs the observed spectrum.
    q = curves[:, 2]
    q[:, TIMES <= -0.065] = 0
    q[:, TIMES >= 0.065] = 1
    q[:] = gaussian_filter1d(np.maximum.accumulate(q.clip(0, 1), axis=1), 0.8, axis=1)
    if strength == 0:
        curves[:] = mu
    return curves


def crps(samples, truth):
    """Per-point score of an empirical predictive distribution, draw axis first."""
    if len(samples) == 0 or samples.shape[1:] != truth.shape:
        raise ValueError("Incompatible ensemble and reference")
    sorted_draws = np.sort(samples, axis=0)
    n = len(sorted_draws)
    weight = (2 * np.arange(n) + 1 - n) / n**2
    distance = np.tensordot(weight, sorted_draws, axes=1)
    return abs(samples - truth).mean(axis=0) - distance
