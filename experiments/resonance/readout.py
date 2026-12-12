"""Portable multi-label inference from a fixed physical descriptor and optional detector priors."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import expit, logit

from orchestra.parts import NTRAIN, PARTS

MODELS = Path("runs/resonance/models")
NAMES = (
    "flute",
    "oboe",
    "clarinet",
    "bassoon",
    "french_horn",
    "trumpet",
    "trombone",
    "timpani",
    "violin",
    "viola",
    "cello",
    "double_bass",
)
BOUNDS = np.array([(p.low, p.high) for p in PARTS[:NTRAIN]])
VARIANTS = ("pitch", "wave", "control", "plain", "body", "templates", "fusion")


@dataclass(frozen=True)
class Detector:
    real: np.ndarray
    section: np.ndarray
    timbre: np.ndarray


def allowed(notes):
    return (notes[:, 2, None] >= BOUNDS[:, 0]) & (notes[:, 2, None] <= BOUNDS[:, 1])


def neighbors(notes):
    """Fixed-degree nearby graph. Repeated, chained and simultaneous notes differ."""
    start, end, p = notes.T
    i = np.arange(len(start))
    _, j = cKDTree(start[:, None]).query(start[:, None], k=min(len(start), 65))
    j = j.reshape(len(i), -1)
    i = np.broadcast_to(i[:, None], j.shape)
    keep = (abs(start[i] - start[j]) < 2.1) & (i != j)
    i, j = i[keep], j[keep]
    dt = start[j] - start[i]
    dp = abs(p[j] - p[i])
    gap = np.where(dt >= 0, start[j] - end[i], start[i] - end[j])
    link = np.exp(-1.75 * abs(dt) - 4.5 * abs(gap) - 0.17 * dp)

    def graph(w):
        return csr_matrix((w.astype(np.float32), (i, j)), shape=(len(notes), len(notes)))

    yield graph(link * (dt < -0.065))
    yield graph(link * (dt > 0.065))
    yield graph(np.exp(-abs(dt)) * (dp == 0) * (abs(dt) > 0.075))
    yield graph(np.exp(-0.5 * (dt / 0.055) ** 2) * (dp > 0))
    yield graph(np.exp(-abs(dt) / 1.1) * (abs(dt) > 0.12))


def relative(prior):
    a, b = np.partition(prior, -2, axis=1)[:, -2:].T
    rival = np.where(prior == b[:, None], a[:, None], b[:, None])
    return [prior, rival, prior - rival, prior / (0.05 + prior.sum(axis=1, keepdims=True))]


def features(e, detector=None):
    """All candidates get identical feature slots. Missing controls are zero-filled."""
    notes = e.notes
    n = len(notes)
    p = notes[:, 2, None]
    gap = p - BOUNDS[:, 0]
    position = gap / (BOUNDS[:, 1] - BOUNDS[:, 0])

    def repeat(x):
        return np.broadcast_to(x[:, None, :], (n, NTRAIN, x.shape[-1]))

    pitch = np.stack([gap, p - BOUNDS[:, 1], position, abs(position - 0.5)], axis=2)
    pitch = np.concatenate(
        [
            pitch,
            repeat(np.column_stack([p, np.log(notes[:, 1] - notes[:, 0] + 0.01)])),
            np.broadcast_to(np.eye(NTRAIN), (n, NTRAIN, NTRAIN)),
        ],
        axis=2,
    )
    # First 28 contain onset, shape, width and spatial summaries. Include the
    # low partial vectors for unmasked, isolated and attack evidence as well.
    body = repeat(
        np.column_stack([e.body[:, :28], e.body[:, 28:38], e.body[:, 48:58], e.body[:, 68:78]])
    )
    timbre = e.section
    baseline = np.zeros((n, NTRAIN), np.float32)
    if detector is None:
        context = np.zeros((n, NTRAIN, 26), np.float32)
    else:
        prior = detector.section[:, :NTRAIN]
        if (
            prior.shape != (n, NTRAIN)
            or detector.real.shape != (n,)
            or detector.timbre.shape != prior.shape
        ):
            raise ValueError("Detector shape must match the candidate list")
        baseline = logit(np.clip(prior, 0.002, 0.998))
        weight = detector.real[:, None]
        pieces = [
            *relative(prior),
            *relative(detector.timbre),
            prior * weight,
            np.broadcast_to(weight, prior.shape),
            np.broadcast_to(prior.sum(axis=1, keepdims=True), prior.shape),
        ]
        for graph in neighbors(notes):
            support = graph @ weight
            score = graph @ (prior * weight)
            pieces.extend([score, score / (0.1 + support), graph @ (detector.timbre * weight)])
        context = np.stack(pieces, axis=2)
    return tuple(np.asarray(z, dtype=np.float32) for z in (pitch, body, timbre, context, baseline))


def matrix(parts, kind):
    if kind not in VARIANTS:
        raise ValueError("Unknown combination of evidence")
    pitch, body, timbre, context, base = parts
    if kind == "plain":
        # A simple matched control sees the same detector scores and the
        # first ten unmasked harmonic magnitudes, without the subtraction.
        original = body
        body = np.zeros_like(original)
        body[..., 28:38] = original[..., 28:38]
    values = [
        pitch,
        body if kind in ("wave", "plain", "body", "fusion") else np.zeros_like(body),
        timbre if kind in ("wave", "templates", "fusion") else np.zeros_like(timbre),
        context if kind not in ("pitch", "wave") else np.zeros_like(context),
    ]
    return np.concatenate(values, axis=-1), base if kind not in (
        "pitch",
        "wave",
    ) else np.zeros_like(base)


def evaluate(parts, weights, mask):
    """Independent conditional probabilities given a true attack at this pitch."""
    x, b = matrix(parts, str(weights["kind"]))
    x = np.clip((x[mask] - weights["mean"]) / weights["scale"], -4, 4)
    y = np.zeros_like(b)
    estimates = []
    for w1, b1, w2, b2 in zip(*(weights[k] for k in ("w1", "b1", "w2", "b2")), strict=True):
        hidden = x @ w1 + b1
        estimates.append(expit(b[mask] + (hidden * expit(hidden)) @ w2 + b2))
    y[mask] = np.mean(estimates, axis=0)
    return y


def reconcile(prior, estimate, *, conservative=False):
    """Keep two unsupported detector slots. Optionally decline uncertain swaps."""
    prior = prior[:, :NTRAIN]
    result = estimate.copy()
    # No trombone positives in the training split and no pitched timpani
    # library. Keep the first detector's decisions for these two labels.
    result[:, 6:8] = prior[:, 6:8]
    if conservative:

        def margin(scores):
            top = np.partition(scores, -2, axis=1)[:, -2:]
            return top[:, 1] - top[:, 0]

        swap = prior.argmax(axis=1) != result.argmax(axis=1)
        veto = swap & (margin(result) < margin(prior) + 0.10)
        result[veto] = prior[veto]
    return result


def predict(evidence, fit_path=MODELS / "wave.npz", *, detector=None, conservative=False):
    """Return one independent score per proposal and section in PARTS[:12] order."""
    with np.load(fit_path, allow_pickle=False) as archive:
        weights = dict(archive)
    conditional = str(weights["kind"]) not in ("wave", "pitch")
    if conditional and detector is None:
        raise ValueError("This model needs first-level detector scores")
    if not len(evidence.notes):
        return np.zeros((0, NTRAIN), np.float32)
    # The detector graph has at most 64 neighbors per attack. Form the
    # dense neural input only for the current batch.
    parts = features(evidence, detector if conditional else None)
    answers = []
    for i in range(0, len(evidence.notes), 1024):
        batch = slice(i, i + 1024)
        answers.append(evaluate([x[batch] for x in parts], weights, allowed(evidence.notes[batch])))
    result = np.vstack(answers)
    return reconcile(detector.section, result, conservative=conservative) if conditional else result
