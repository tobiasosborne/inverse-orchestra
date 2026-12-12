"""Combine independent clock rankings, then condition event decisions on the winner."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from .accents import structure
from .clock import features
from .events import assemble, estimate, staff_features
from .links import predict_links
from .models import Decoder, Ranker


def relative(x):
    return np.column_stack([x, (x - x.mean(axis=0)) / np.maximum(0.001, x.std(axis=0))])


@dataclass
class Choice:
    """Conditional logit trained with one probability distribution per excerpt."""

    scale: StandardScaler
    weights: np.ndarray

    def scores(self, x):
        z = self.scale.transform(x).clip(-5, 5)
        return (z - z.mean(axis=0)) @ self.weights

    @classmethod
    def learn(cls, groups, labels):
        scale = StandardScaler().fit(np.vstack(groups))
        x = []
        y = []
        for group, label in zip(groups, labels, strict=True):
            z = scale.transform(group).clip(-5, 5)
            x.append(z - z.mean(axis=0))
            target = np.maximum(0, label - 0.3) ** 3
            if target.sum() == 0:
                raise ValueError("A training example needs a supported clock")
            y.append(target / target.sum())

        def objective(w):
            p = [softmax(group @ w) for group in x]
            loss = sum(-q @ np.log(prob.clip(1e-300, 1)) for q, prob in zip(y, p, strict=True))
            grad = sum(v.T @ (prob - q) for v, prob, q in zip(x, p, y, strict=True))
            return loss + 5 * (w @ w), grad + 10 * w

        fit = minimize(
            objective,
            np.zeros(x[0].shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 200},
        )
        if not np.isfinite(fit.fun):
            raise ValueError("Nonfinite ranking loss")
        return cls(scale, fit.x)


def add_edge(d, edge):
    """Use a second acoustic view to recover the start of a clipped performance."""
    if edge is None:
        return d
    first = float(d["meta"][d["repair"] > 0, 0].min())
    extra = (
        (edge["meta"][:, 0] < first - 0.15) & (edge["repair"] > 0.7) & (edge["meta"][:, 1] > 0.10)
    )
    if not extra.any():
        return d
    result = dict(d)
    for k in ("meta", "repair", "prob", "shape", "emb", "hidden"):
        result[k] = np.concatenate([d[k], edge[k][extra]])
    result["meta"][:, 0] = np.maximum(result["meta"][:, 0], 0.0)
    return result


@dataclass
class Council:
    original: Decoder
    extended: Ranker
    choice: Choice
    extra_choice: Choice
    values: tuple
    link: object

    def rank(self, d):
        options, base = features(d)
        augmented = relative(np.column_stack([base, structure(d, options)]))
        scores = self.original.ranker.scores(base) + self.extended.scores(augmented)
        scores += 0.5 * (self.choice.scores(base) + self.extra_choice.scores(augmented))
        return [(options[i], float(scores[i] / 2)) for i in np.argsort(-scores)]

    def decode(self, d, path, edge=None):
        d = add_edge(d, edge)
        staff = self.original.staff.predict_proba(staff_features(d))
        links = predict_links(self.link, d)
        parts, _, triplets = estimate(d, path, staff, self.values, links, 0.8)
        return assemble(path, parts, triplets)

    def predict(self, d, edge=None):
        ranking = self.rank(d)
        score, ledger = self.decode(d, ranking[0][0], edge)
        return score, ledger, ranking
