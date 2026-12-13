"""Low-capacity calibration on a fixed section-by-pitch proposal lattice."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from orchestra.parts import NTRAIN, PARTS

from .pairs import link

VERSION = "corroboration/1"
SELF = ("constant", "log_odds", "pitch_peak", "support", "trees", "prior", "vote")
PEER = (
    "linked",
    "nearby",
    "peer",
    "sqrt_peer",
    "peak",
    "sqrt_peak",
    "score_nearby",
    "peer_votes",
    "support",
    "agreement",
    "crossed",
)
N = len(SELF) + len(PEER)


def field(p):
    return logit(np.clip(p, 1.0e-6, 1 - 1.0e-6))


def local_fields(evidence, p):
    def spread(y):
        return np.broadcast_to(y[:, None], p.shape)

    return np.stack(
        (
            np.ones_like(p),
            field(p) / 3,
            spread(p.max(1)),
            spread(evidence.support),
            evidence.boosted - evidence.forest,
            evidence.prior[:, :NTRAIN],
            evidence.vote,
        ),
        axis=2,
    )


def assess(local, p, peer, *, displacement=0.0, gate=True, rotate=False):
    target, lag, trust = link(local, peer, displacement=displacement, gate=gate)
    exists = target >= 0
    q = peer.other.scores("joint")
    # Leave an unmatched peer exactly empty. Avoid negative indexing.
    linked = np.zeros_like(p)
    vote = np.zeros_like(p)
    strength = np.zeros(len(p))
    ix = target[exists]
    linked[exists] = q[ix]
    vote[exists] = peer.other.vote[ix]
    strength[exists] = peer.other.support[ix]
    if rotate:
        linked = np.roll(linked, 1, axis=1)
        vote = np.roll(vote, 1, axis=1)

    def spread(y):
        return np.broadcast_to(y[:, None], p.shape)

    close = spread(exists * np.exp(-0.5 * (lag / 0.067) ** 2))
    peak = spread(linked.max(axis=1))
    row = np.stack(
        [
            spread(exists),
            close,
            linked,
            np.sqrt(linked),
            peak,
            np.sqrt(peak),
            linked * close,
            vote,
            spread(strength),
            np.sqrt(linked * p),
            (peak - linked) * p,
        ],
        axis=2,
    )
    return row, trust


def eligible(pitch):
    return np.column_stack([(pitch >= part.low) & (pitch <= part.high) for part in PARTS[:NTRAIN]])


@dataclass(frozen=True)
class Rows:
    proposals: np.ndarray
    base: np.ndarray
    weight: np.ndarray
    design: np.ndarray


def features(local, key, partners, **options):
    """Gate the full log-odds correction by absolute support, including local terms.

    Average over distinct partners. Unsupported intervals contribute zero
    to this mean, so tiny trust cannot be amplified back to full influence.
    """
    p = local.scores("joint")
    if (
        p.shape != (len(local.meta), NTRAIN)
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Expect one probability per proposed pitch and section")
    x = np.zeros((*p.shape, N), float)
    total = np.zeros(len(p))
    seen = {key}
    for peer in partners:
        if peer.key in seen:
            continue
        seen.add(peer.key)
        rows, trust = assess(local, p, peer, **options)
        if not np.isfinite(trust).all() or np.any((trust < 0) | (trust > 1)):
            raise ValueError("Invalid alignment weights")
        x[:, :, len(SELF) :] += trust[:, None, None] * rows
        total += trust
    x[:, :, : len(SELF)] = total[:, None, None] * local_fields(local, p)
    count = max(1, len(seen) - 1)
    x /= count
    weight = (total / count)[:, None] * eligible(local.meta[:, 2]) * (p > 0) * (p < 1)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite input to the calibrator")
    return Rows(local.meta[:, :3].copy(), p, weight, x)


@dataclass(frozen=True)
class Model:
    self_only: tuple
    paired: tuple

    def __post_init__(self):
        for values, n in ((self.self_only, len(SELF)), (self.paired, N)):
            if np.shape(values) != (n,) or not np.isfinite(values).all():
                raise ValueError("Wrong number or type of model weights")

    def save(self, file):
        data = {"format": VERSION, "columns": SELF + PEER, **asdict(self)}
        with file.open("x") as f:
            json.dump(data, f, sort_keys=True, allow_nan=False)
            f.write("\n")

    @classmethod
    def load(cls, file, digest):
        raw = file.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Unrecognized model digest")
        data = json.loads(raw)
        if data.get("format") != VERSION or data.get("columns") != list(SELF + PEER):
            raise ValueError("Unrecognized feature order")
        return cls(tuple(data["self_only"]), tuple(data["paired"]))


def fit(examples, ridge=6.0):
    """Estimate a log-odds adjustment with and without peer columns."""
    rows = []
    for f, target in examples:
        mask = f.weight > 0
        if target.shape != mask.shape or not np.isin(target, [0, 1]).all():
            raise ValueError("Training labels must be binary per section")
        rows.append((f.design[mask], field(f.base[mask]), target[mask].astype(float)))
    x, base, y = [np.concatenate(col) for col in zip(*rows, strict=True)]
    if not len(y) or not 0 < y.sum() < len(y) or not ridge > 0:
        raise ValueError("Need positive and negative targets and regularization")

    def estimate(n):
        X = np.ascontiguousarray(x[:, :n])

        def objective(w):
            z = base + X @ w
            loss = np.sum(np.logaddexp(z, 0) - z * y) + 0.5 * ridge * (w @ w)
            return loss, X.T @ (expit(z) - y) + ridge * w

        result = minimize(
            objective,
            np.zeros(n),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1.0e-11, "maxiter": 500},
        )
        if not result.success:
            raise ValueError(result.message)
        return tuple(result.x.tolist())

    return Model(estimate(len(SELF)), estimate(N))


def apply(local, rows, model, method="paired"):
    """Return scores for the same decoder, without moving or copying notes."""
    if method not in ("self", "paired", "unchanged"):
        raise ValueError("Unknown interpretation")
    p = local.scores("joint")
    if not np.array_equal(rows.proposals, local.meta[:, :3]) or not np.array_equal(rows.base, p):
        raise ValueError("Mismatched proposal order")
    if method == "unchanged" or not rows.weight.any():
        return replace(local, boosted=p)
    weights = model.self_only if method == "self" else model.paired
    delta = rows.design[:, :, : len(weights)] @ weights
    # The design is already multiplied by local reliability. Bound even
    # especially large extrapolations by that same reliability.
    delta = np.clip(delta, -4 * rows.weight, 4 * rows.weight)
    shifted = np.where((rows.weight > 0) & (delta != 0), p / (p + (1 - p) * np.exp(-delta)), p)
    return replace(local, boosted=shifted)
