"""Fit harmonic excitation and a shared absolute-frequency response.

The local bases are independent across harmonic indices. Eliminating their
coefficients first reduces a large sparse ridge fit to one small dense solve.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from .features import LIMIT, H, db, hz, norm

ARMS = ("mean", "nearest", "local", "no_resonance", "no_dynamics", "combined")


def rbf(x, start, stop, step, width):
    centers = np.arange(start, stop, step)
    return np.exp(-0.5 * ((x[:, None] - centers) / width) ** 2)


def excitation(p, d, lo, hi):
    # Wide kernels extrapolate a register. Narrow ones can use a nearby
    # pitch but still share the broad response when a register is missing.
    broad = rbf(p, lo - 3, hi + 4, 4, 4.5)
    narrow = rbf(p, lo, hi + 1, 1, 0.80)
    columns = [np.full(len(p), 6.0), broad, 1.15 * narrow]
    if d is not None:
        columns += [1.8 * d, 0.6 * d**2, 0.55 * d[:, None] * broad]
    return np.column_stack(columns)


def resonances(frequency, d):
    octaves = np.log2(frequency / 440)
    broad = rbf(octaves, -4.5, 5, 0.16, 0.18)
    fine = rbf(octaves, -4.5, 5, 0.060, 0.066)
    columns = [broad, 1.3 * fine]
    if d is not None:
        columns += [0.72 * d[:, None] * broad, 0.26 * (d[:, None] ** 2) * broad]
    return np.column_stack(columns)


@dataclass
class Profile:
    variant: str
    pitches: np.ndarray
    dynamics: np.ndarray
    shapes: np.ndarray
    weights: np.ndarray | None = None
    response: np.ndarray | None = None

    def predict(self, pitch, dynamic):
        """One attack and sustain vector per query. Dynamic ranges from -1 to 1."""
        p, d = np.broadcast_arrays(np.atleast_1d(pitch), np.atleast_1d(dynamic))
        freq = hz(p[:, None]) * H
        valid = freq < LIMIT
        if self.variant == "nearest":
            distance = (p[:, None] - self.pitches) ** 2 + 9 * (d[:, None] - self.dynamics) ** 2
            y = self.shapes[distance.argmin(axis=1)]
        elif self.variant == "local":
            w = local_weights(self.pitches, self.dynamics, p, d, 2.3, 28 / 36)
            y = np.einsum("pq,qsh->psh", w, self.shapes**0.55) ** (1 / 0.55)
        elif self.variant == "mean":
            y = np.broadcast_to(self.shapes, (len(p), 2, len(H)))
        else:
            dyn = None if self.variant == "no_dynamics" else d
            x = excitation(p, dyn, self.pitches.min(), self.pitches.max())
            levels = np.einsum("nx,hxs->nhs", x, self.weights)
            if self.response is not None:
                dyn_h = None if dyn is None else np.broadcast_to(d[:, None], valid.shape)[valid]
                levels[valid] += resonances(freq[valid], dyn_h) @ self.response
            levels -= 20 * np.log10(H)[None, :, None]
            y = np.power(10, levels.transpose(0, 2, 1).clip(-60, 0) / 20)
        return norm(y * valid[:, None, :])


def fit(p, d, shapes, variant="combined"):
    if variant not in ARMS or not len(p):
        raise ValueError("Expected known variant and nonempty training set")
    p, d, a = map(np.asarray, (p, d, shapes))
    profile = Profile(variant, p, d, a)
    if variant in ("local", "nearest"):
        return profile
    freq = hz(p[:, None]) * H
    valid = freq < LIMIT
    if variant == "mean":
        count = valid.sum(axis=0)
        levels = (db(a) * valid[:, None, :]).sum(axis=0) / count.clip(min=1)
        profile.shapes = np.where(count > 0, np.power(10, levels / 20), 0.001)
        return profile

    dyn = None if variant == "no_dynamics" else d
    x = excitation(p, dyn, p.min(), p.max())
    # Center unobserved partials at a simple -6 dB/octave roll-off.
    residual = db(a) + 20 * np.log10(H)
    k = 0 if variant == "no_resonance" else resonances(freq[:, 0], dyn).shape[1]
    normal = np.eye(k)
    rhs = np.zeros((k, 2))
    blocks = []
    for j in range(len(H)):
        use = valid[:, j]
        u = x[use]
        v = residual[use, :, j]
        z = np.zeros((len(u), k))
        if k:
            z = resonances(freq[use, j], None if dyn is None else dyn[use])
        # Solve the partial-specific equations for both phases and the
        # shared coefficients. All diagonal ridge penalties are one.
        proj = solve(u.T @ u + np.eye(u.shape[1]), u.T @ np.column_stack([v, z]), assume_a="pos")
        blocks.append(proj)
        if k:
            normal += z.T @ (z - u @ proj[:, 2:])
            rhs += z.T @ (v - u @ proj[:, :2])
    blocks = np.stack(blocks)
    profile.weights = blocks[:, :, :2]
    if k:
        profile.response = solve(normal, rhs, assume_a="pos")
        profile.weights = profile.weights - blocks[:, :, 2:] @ profile.response
    return profile


def local_weights(p, d, query_p, query_d, pitch_width, dynamic_width):
    logits = -0.5 * (
        ((query_p[:, None] - p) / pitch_width) ** 2 + ((query_d[:, None] - d) / dynamic_width) ** 2
    )
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)
