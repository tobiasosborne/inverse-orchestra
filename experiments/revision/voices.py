"""Section likelihood from equal-budget renderings of one fixed pitch and attack."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from experiments.chamber.trajectory import balanced, emission, support
from symphony.score import Chair

from .candidates import Neighbors
from .challenge import CONTROLS, summarize
from .matching import _best
from .tone import RATE, fit_players

ARMS = ("joint", "spectral", "signed", "alone", "generic", "wrong", "shift")
METHODS = ("detector", *ARMS)


def detector(d, pool, seats):
    native, mean, outside = support(d, seats)
    line = emission(d, seats)
    adjusted = balanced(line)
    lane = Neighbors(pool.primary)
    rows = []
    for j, n in enumerate(pool.primary):
        if n.start < pool.cut:
            continue
        choices = []
        for i, chair in enumerate(seats):
            occ, motion = lane.continuity(replace(n, chair=chair), (j,))
            low, high = chair.part.low, chair.part.high
            choices.append(
                [
                    line[j, i],
                    adjusted[j, i],
                    outside[j, i] > 0,
                    native[j, i],
                    mean[j, i],
                    n.chair == chair,
                    n.chair.section == chair.section,
                    occ,
                    motion,
                    abs(n.pitch - (low + high) / 2) / (high - low),
                    np.exp(-abs(n.pitch - low) / 5),
                    np.exp(-abs(n.pitch - high) / 5),
                ]
            )
        rows.append(choices)
    return np.asarray(rows, float)


def auditions(y, pool, seats, arm):
    players = fit_players(y, pool.primary, len(y) / RATE * 0.35, chairs=seats)
    x = y
    if arm == "wrong":
        players = players.permuted()
    if arm == "generic":
        players = players.generic()
    if arm == "shift":
        x = y.copy()
        j = round((pool.cut - 0.2) * RATE)
        x[j:] = np.roll(x[j:], round(0.381966 * (len(x) - j)))
    scene, active = summarize(
        x, pool.primary, players, pool.cut, CONTROLS[arm], sweeps=0 if arm == "alone" else 2
    )
    result = []
    for j, n in enumerate(pool.primary):
        if n.start < pool.cut:
            continue
        if j in active:
            active[j].rendered.add(scene, -1)
        gains = np.array([-scene.offer(replace(n, chair=c), players[c]).cost for c in seats])
        log = np.log(0.001 + gains.clip(min=0))
        result.append(
            np.column_stack([gains, log, gains / (0.01 + max(abs(gains))), gains == gains.max()])
        )
        if j in active:
            active[j].rendered.add(scene, 1)
    return np.array(result)


def design(prior, scores, arm):
    x = prior if arm == "detector" else np.concatenate([prior, scores], axis=2)
    return x - x.mean(axis=1, keepdims=True)


def learn(groups, regularization=16.0):
    """Conditional logit. Marginalize over all chairs of the right section."""
    scale = np.maximum(
        0.001, np.std(np.vstack([x.reshape(-1, x.shape[2]) for x, _ in groups]), axis=0)
    )
    batches = [((x / scale).clip(-5, 5), target) for x, target in groups]

    def objective(w):
        result = 0.5 * regularization * (w @ w)
        gradient = regularization * w
        for x, right in batches:
            p = softmax(x @ w, axis=1)
            mass = np.sum(p * right, axis=1)
            result -= np.log(mass.clip(min=1e-16)).sum()
            gradient += np.einsum("ab,abi->i", p - p * right / mass[:, None], x)
        return result, gradient

    fit = minimize(objective, np.zeros(len(scale)), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError(fit.message)
    return scale, fit.x


def predict(x, scale, w):
    return softmax((x / scale).clip(-5, 5) @ w, axis=1)


@dataclass(frozen=True)
class Option:
    row: int
    index: int
    current: int
    proposed: int


def options(score, seats, rows):
    """An alternative chair must be available throughout most of the note."""
    lane = Neighbors(score.attacks)
    sources = {a.source: i for i, a in enumerate(score.attacks)}
    counts = Counter(a.source for a in score.attacks)
    found = []
    for j, r in enumerate(rows):
        if counts[r] != 1:
            continue
        i = sources[r]
        note = score.attacks[i]
        for k, c in enumerate(seats):
            if note.chair.section == c.section or not c.part.low <= note.pitch <= c.part.high:
                continue
            occ, _ = lane.continuity(replace(note, chair=c), (i,))
            if occ < 0.35:
                found.append(Option(j, i, seats.index(note.chair), k))
    return found


def select(score, rows, seats, posteriors, gains):
    changes = options(score, seats, rows)
    spans = [(score.attacks[c.index].start, score.attacks[c.index].end) for c in changes]
    sections = np.array([chair.section for chair in seats])
    same = sections[:, None] == sections
    values = {k: p @ same for k, p in posteriors.items()}

    def merit(method):
        return [
            values[method][c.row, c.proposed]
            - values[method][c.row, c.current]
            + 0.01 * posteriors[method][c.row, c.proposed]
            for c in changes
        ]

    def action(method, threshold, protect=False):
        candidates = []
        weights = merit(method)
        for i in np.argsort(-np.array(weights), kind="stable"):
            c = changes[i]
            p = values[method][c.row, c.proposed]
            if p < threshold or (protect and gains[c.row, c.proposed] <= gains[c.row, c.current]):
                continue
            a, b = spans[i]
            if all(a >= spans[k][1] + 0.2 or b + 0.2 <= spans[k][0] for k in candidates):
                candidates.append(int(i))
        return candidates

    result = {"protected": action("joint", 0.80, True)}
    n = len(result["protected"])
    for k in METHODS:
        result[k] = action(k, 0.8)
        result["match_" + k] = _best(range(len(changes)), merit(k), spans, n)
    for k in ("joint", "detector"):
        for t in (0.50, 0.90, 0.95):
            result[f"{k}_{round(t * 100)}"] = action(k, t)
    return {
        name: sorted((changes[i].index, changes[i].proposed) for i in ids)
        for name, ids in result.items()
    }


def chairs_from(table):
    return tuple(Chair(**d) for d in table)
