"""Choice of additional attack boundaries from the same raw opportunity pool."""

from collections import Counter

import numpy as np
from scipy.special import expit

from .editor import write
from .reattack import split_at

METHODS = ("detector", "flux", "joint", "signed", "power", "plain", "wrong", "shift")


def features(sensor, flux, detail, method):
    if method == "detector":
        return sensor
    if method == "flux":
        return np.column_stack((sensor, flux))
    key = "joint" if method in {"signed", "power"} else method
    x = detail[key][:, :8]
    if method == "signed":
        x = x[:, :4]
    if method == "power":
        x = x[:, 4:]
    return np.column_stack((sensor, flux, x))


def matrix(raw, method):
    return features(
        np.asarray(raw["detector"]),
        np.asarray(raw["flux"]),
        {k: np.asarray(v) for k, v in raw["measured"].items()},
        method,
    )


def probability(model, x):
    return expit(
        model.weights[0] + ((x - model.center) / model.scale).clip(-5, 5) @ model.weights[1:]
    )


def select(score, candidates, posteriors, detail):
    """The main rule requires a posterior of 0.5 and a reduction in held-out error."""
    count = Counter(n.source for n in score.attacks)
    eligible = np.array([count[b.source] == 1 for b in candidates])
    gains = np.asarray(detail["joint"])
    active = eligible & (posteriors["joint"] >= 0.5) & (gains[:, 2] + gains[:, 6] > 0)
    decisions = {"protected": tuple(map(int, np.flatnonzero(active)))}
    budget = int(active.sum())
    # A second, preassigned budget avoids attributing differences in
    # propensity to split to differences in the ranking of times.
    depth = max(1, round(len(candidates) / 200))
    for k, p in posteriors.items():
        order = np.argsort(-np.where(eligible, p, -np.inf), kind="stable")
        order = [int(i) for i in order if eligible[i]]
        decisions[k] = tuple(i for i in order if p[i] >= 0.5)
        decisions["match_" + k] = tuple(order[:budget])
        decisions["top_" + k] = tuple(order[:depth])
    return decisions


def apply_splits(score, clock, candidates, p, ids):
    return write(score, split_at(score, candidates, ids, p), clock)
