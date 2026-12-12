"""Generate independent, multi-label section proposals and grounded performance events."""

from dataclasses import dataclass

import numpy as np

from orchestra.evidence import decode_events, posteriors
from orchestra.parts import NTRAIN, PARTS, PERC
from symphony.score import Attack, Chair

from .pool import regions


@dataclass(frozen=True)
class Evidence:
    meta: np.ndarray
    support: np.ndarray
    prior: np.ndarray
    vote: np.ndarray
    boosted: np.ndarray
    forest: np.ndarray
    together: np.ndarray

    def scores(self, method):
        base = self.prior[:, :NTRAIN] * self.support[:, None]
        if method == "base":
            return base
        if method == "vote":
            return self.vote
        if method == "boost":
            return self.boosted
        if method == "forest":
            return self.forest
        if method == "joint":
            return 0.45 * self.boosted + 0.35 * self.forest + 0.20 * base
        raise ValueError("Unknown estimator")


def infer(blocks, weights, model):
    """Reduce alternate observations, then discard large neighbor matrices."""
    pieces = []
    for op in regions(blocks, weights):
        x = op.features.reshape(-1, op.features.shape[2])
        prob = [
            model[k].predict_proba(x)[:, 1].reshape(-1, NTRAIN)
            for k in ("boost", "forest", "together")
        ]
        pieces.append(Evidence(op.meta, op.support, op.prior, op.vote, *prob))
    if not pieces:
        raise ValueError("No pitched events")
    return Evidence(
        **{k: np.concatenate([getattr(piece, k) for piece in pieces]) for k in vars(pieces[0])}
    )


def select(meta, scores, threshold, radius=0.067):
    """Suppress repeats per section, never across players at a shared pitch."""
    if scores.ndim != 2 or len(scores) != len(meta) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for each attack")
    levels = np.broadcast_to(np.asarray(threshold, float), (scores.shape[1],))
    if not np.all((0 < levels) & (levels <= 1)) or not radius > 0:
        raise ValueError("Invalid detection limits")
    for part in range(scores.shape[1]):
        instrument = PARTS[part]
        lookup = {}
        for i in np.argsort(-scores[:, part], kind="stable"):
            if scores[i, part] < levels[part]:
                break
            a, _, p = meta[i, :3]
            if not instrument.low <= p <= instrument.high:
                continue
            key = int(a // radius)
            if any(abs(a - lookup.get((p, h), -2.0)) < radius for h in (key - 1, key, key + 1)):
                continue
            lookup[p, key] = a
            yield int(i), part


def play_level(env):
    """One local level estimate for all members of a simultaneous attack."""
    if env.ndim != 1 or not len(env) or not np.isfinite(env).all() or env.min() < 0:
        raise ValueError("Invalid amplitude envelope")
    db = 20 * np.log10(env + 1.0e-7)
    quiet, full = np.percentile(db, [15, 95])
    ref = max(10.0, full - quiet)
    return np.clip(np.rint(78.0 + (db - 0.5 * (quiet + full)) * 54.0 / ref), 28, 115).astype(int)


def events(evidence, env, method="joint", threshold=0.25, *, additional=False, duplicate=None):
    """Retain separate candidates for new families, same-pitch desks, and unisons."""
    level = play_level(env)
    priors = evidence.scores(method)
    scores = priors
    limits = np.full(priors.shape[1], threshold, dtype=float)
    if additional:
        # The twelve training labels do not include voice, harp, piccolo,
        # tuba or organ. Require direct detector evidence for these colors.
        other = evidence.prior[:, NTRAIN:] * evidence.support[:, None]
        scores = np.column_stack([scores, other])
        limits = np.r_[limits, np.full(other.shape[1], 0.36)]
        limits[PERC] = 1.0
    notes = []
    for i, k in select(evidence.meta, scores, limits):
        a, b, p = evidence.meta[i, :3]
        vel = int(level[min(len(level) - 1, round(a * 50) + 2)])
        copies = 1
        if duplicate is not None and k < NTRAIN and evidence.together[i, k] >= duplicate:
            copies = 2
        for chair in range(1, copies + 1):
            notes.append(
                Attack(
                    float(a),
                    float(b),
                    int(p),
                    Chair(k, chair),
                    vel,
                    float(evidence.support[i].clip(0, 1)),
                    float(scores[i, k].clip(0, 1)),
                    i,
                )
            )
    return sorted(notes, key=lambda n: (n.start, n.pitch, n.chair))


def original(d, weights):
    """The unaltered single-view detector is retained as a fallback and control."""
    if not len(d["meta"]):
        return []
    level = play_level(d["env"])
    result = decode_events(d, *posteriors(d, weights))
    return [
        Attack(
            e.start,
            e.end,
            e.pitch,
            Chair(e.part),
            int(level[min(len(level) - 1, round(e.start * 50) + 2)]),
            e.confidence,
            # The historical vocal support factor can lift the heuristic
            # score above one. Keep the event and saturate the bounded field.
            min(float(e.affinity), 1.0),
        )
        for e in result
    ]
