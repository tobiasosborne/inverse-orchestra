"""Solve local integer counts exactly and price agreement across disjoint phrases."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


@dataclass
class Solution:
    index: np.ndarray
    utility: float
    margin: list
    solver: str


def scores(options, smooth=6.0):
    unary = [np.array([v.score for v in group], float) for group in options]
    pair = []
    for i in range(len(options) - 1):
        right = np.array([v.right for v in options[i]])
        left = np.array([v.left for v in options[i + 1]])
        pair.append(-smooth * np.minimum((right[:, None] - left) ** 2, 0.32))
    return unary, pair


def independent(unary, pair):
    value = unary[0]
    links = []
    for k, change in enumerate(pair):
        options = value[:, None] + change
        pred = options.argmax(axis=0)
        value = unary[k + 1] + options[pred, np.arange(len(pred))]
        links.append(pred)
    path = [value.argmax()]
    for pred in reversed(links):
        path.append(pred[path[-1]])
    return np.array(path[::-1], int)


@dataclass
class Constraint:
    terms: dict
    tolerance: float
    price: float

    def residual(self, path):
        return float(sum(row[path[j]] for j, row in self.terms.items()))

    def cost(self, delta):
        return self.price * np.maximum(0.0, np.abs(delta) - self.tolerance)


def constraint(options, relation, strength):
    """Integrate both intervals as linear functions of the count choices."""
    span = {}
    r = relation
    for start, stop, sign, endpoint in ((r.first, r.stop, 1.0, 0), (r.other, r.end, -1.0, 2)):
        for j in range(start, stop):
            if r.endpoints:
                t = r.endpoints[endpoint : endpoint + 2]
                # Linear interpolation clips intervals outside this link.
                row = [
                    np.diff(np.interp(t, v.frames, np.arange(v.count + 1)))[0] for v in options[j]
                ]
            else:
                row = [v.count for v in options[j]]
            span[j] = sign * np.array(row)
    return Constraint(span, 0.22 if r.endpoints else 0.0, strength * r.weight)


def coupled(unary, pair, penalties):
    """Integer choice per link, transition marginals and soft L1 cycle costs."""
    objective = []
    integer = []
    rows = []
    cols = []
    coeff = []
    lower = []
    upper = []

    def allocate(cost, discrete=False):
        start = len(objective)
        objective.extend(np.ravel(cost))
        integer.extend([discrete] * np.size(cost))
        return np.arange(start, len(objective)).reshape(np.shape(cost))

    def constrain(values, lo, hi):
        for j, v in values:
            rows.append(len(lower))
            cols.append(j)
            coeff.append(v)
        lower.append(lo)
        upper.append(hi)

    x = [allocate(-row, True) for row in unary]
    for entry in x:
        constrain([(i, 1) for i in entry], 1.0, 1.0)
    for j, cost in enumerate(pair):
        joint = allocate(-cost)
        for k, r in enumerate(joint):
            constrain([(v, 1) for v in r] + [(x[j][k], -1)], 0.0, 0.0)
        for k, c in enumerate(joint.T):
            constrain([(v, 1) for v in c] + [(x[j + 1][k], -1)], 0.0, 0.0)
    for rule in penalties:
        error = allocate(np.array([rule.price]))[0]
        delta = []
        for j, row in rule.terms.items():
            delta.extend(zip(x[j], row, strict=True))
        for sign in (-1, 1):
            constrain(
                [(col, sign * a) for col, a in delta] + [(error, -1)], -np.inf, rule.tolerance
            )
    A = coo_matrix((coeff, (rows, cols)), shape=(len(lower), len(objective))).tocsc()
    with warnings.catch_warnings():
        # SciPy forwards the HiGHS thread cap even when not in its own schema.
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads")
        fit = milp(
            objective,
            integrality=integer,
            bounds=Bounds(0, np.inf),
            constraints=LinearConstraint(A, lower, upper),
            options={"threads": 1, "node_limit": 500, "mip_rel_gap": 0.0},
        )
    if not fit.success:
        return None
    return np.array([fit.x[j].argmax() for j in x], int)


def solve(options, returns=(), strength=2.2, smooth=6.0):
    unary, pair = scores(options, smooth)
    path = independent(unary, pair)
    penalties = [constraint(options, r, strength) for r in returns]
    method = "chain"
    if any(p.cost(p.residual(path)) > 0 for p in penalties):
        index = coupled(unary, pair, penalties)
        if index is not None:
            method = "integer program"
            path = index
        else:
            method = "chain fallback"
    utility = sum(unary[j][v] for j, v in enumerate(path))
    utility += sum(p[path[j], path[j + 1]] for j, p in enumerate(pair))
    utility -= sum(p.cost(p.residual(path)) for p in penalties)
    margin = []
    for j, row in enumerate(options):
        local = unary[j].copy()
        if j:
            local += pair[j - 1][path[j - 1]]
        if j < len(pair):
            local += pair[j][:, path[j + 1]]
        for rule in penalties:
            if j in rule.terms:
                change = rule.terms[j] - rule.terms[j][path[j]]
                local -= rule.cost(rule.residual(path) + change)
        delta = local[path[j]] - np.delete(local, path[j]).max() if len(local) > 1 else None
        margin.append(None if delta is None else float(delta))
    return Solution(path, float(utility), margin, method)
