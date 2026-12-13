"""Optional proposal calibration learned on disjoint compositions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .detection import propose, residuals
from .editor import write
from .tone import RATE, mono

FORMAT = "inverse-orchestra/revision-logit-1"
PENALTY = 16.0


def design(prior, residual, method):
    if method == "detector":
        return prior
    if method == "residual":
        return residual
    return np.column_stack((prior, residual))


@dataclass(frozen=True)
class Model:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    method: str

    def score(self, prior, residual):
        x = design(prior, residual, self.method)
        standardized = ((x - self.center) / self.scale).clip(-5, 5)
        return expit(self.weights[0] + standardized @ self.weights[1:])

    def save(self, path):
        with path.open("xb") as file:
            np.savez_compressed(
                file,
                format=FORMAT,
                method=self.method,
                center=self.center,
                scale=self.scale,
                weights=self.weights,
            )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if str(f["format"]) != FORMAT:
                raise ValueError("Unsupported logistic calibration")
            center, scale, weights = (f[k] for k in ("center", "scale", "weights"))
            if center.ndim != 1 or scale.shape != center.shape or len(weights) != 1 + len(center):
                raise ValueError("Malformed coefficients")
            if not np.isfinite(np.r_[center, scale, weights]).all() or np.min(scale) <= 0:
                raise ValueError("Nonfinite calibration")
            return cls(center, scale, weights, str(f["method"]))

    def apply(self, score, y, d, blocks, roster, *, clock=None, threshold=0.75):
        """Apply one fitted head to anonymous observations and a fixed score."""
        signal = mono(y)
        candidates = propose(d, blocks, roster, len(signal) / RATE)
        arm = "joint" if self.method == "residual" else self.method
        measured = None if arm == "detector" else residuals(signal, candidates, arm)
        probabilities = self.score(candidates.evidence, measured)
        decision = decide(score, candidates.trials, probabilities, threshold)
        return apply(score, candidates.trials, decision, clock), decision, probabilities


def learn(x, target, method):
    """Fixed-ridge logistic model. Statistics must come from the fit rows alone."""
    center = x.mean(0)
    scale = np.maximum(0.001, x.std(0))
    z = np.column_stack((np.ones(len(x)), ((x - center) / scale).clip(-5, 5)))
    if not 0 < np.sum(target) < len(x):
        raise ValueError("One-class calibration sample")

    def objective(w):
        scores = z @ w
        residual = expit(scores) - target
        value = np.logaddexp(0, scores).sum() - scores @ target + 0.5 * PENALTY * (w[1:] @ w[1:])
        gradient = z.T @ residual
        gradient[1:] += PENALTY * w[1:]
        return value, gradient

    fit = minimize(
        objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 500}
    )
    if not fit.success:
        raise ValueError(fit.message)
    return Model(center, scale, fit.x, method)


@dataclass(frozen=True)
class Decision:
    add: tuple[int, ...]
    drop: tuple[int, ...]


def offered(score, notes):
    """One external ledger receives all arms. Preserve simultaneous doublings."""
    counts = Counter(a.source for a in score.attacks)
    by_source = {a.source: a for a in score.attacks}
    add = []
    drop = []
    for i, n in enumerate(notes):
        if n.source >= 0 and counts[n.source]:
            orig = by_source[n.source]
            if (n.start, n.end, n.pitch) != (orig.start, orig.end, orig.pitch):
                raise ValueError("Mismatched raw attack")
            if counts[n.source] == 1:
                drop.append(i)
        elif not any(a.pitch == n.pitch and abs(a.start - n.start) < 0.075 for a in score.attacks):
            add.append(i)
    return add, drop


def decide(score, notes, probability, threshold=0.75, *, match=None):
    if (
        not 0.5 <= threshold < 1
        or len(notes) != len(probability)
        or not np.isfinite(probability).all()
    ):
        raise ValueError("Invalid probability threshold or rows")
    add, drop = offered(score, notes)
    if match is not None:
        selected = sorted(add, key=lambda i: -probability[i])[: len(match.add)]
        deleted = sorted(drop, key=lambda i: probability[i])[: len(match.drop)]
    else:
        selected = [i for i in add if probability[i] >= threshold]
        deleted = [i for i in drop if probability[i] < 1 - threshold]
    return Decision(tuple(selected), tuple(deleted))


def apply(score, notes, decision, clock=None):
    removed = {notes[i].source for i in decision.drop}
    events = [n for n in score.attacks if n.source not in removed]
    events.extend(notes[i] for i in decision.add)
    if len(events) != len(score.attacks) + len(decision.add) - len(decision.drop):
        raise ValueError("Duplicate deletion")
    return write(score, tuple(sorted(events, key=lambda n: n.start)), clock)
