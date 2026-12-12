"""Portable inference on content-addressed channel and speed views."""

import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np

from experiments.provenance import file_sha256
from orchestra.parts import NTRAIN, PARTS

from . import graph, timing
from .acoustic import batches, near_mono
from .select import DUPLICATE, THRESHOLD, Proposals, events

FIT = Path("runs/polyphony/fit")
FORMAT = "polyphony/1"
ACOUSTIC_WEIGHT = 0.35


@dataclass(frozen=True)
class Model:
    prior: dict
    detector: tuple
    acoustic: tuple
    timing: dict
    bank: Path


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return data


def load(receipt_sha256, *, folder=FIT):
    """Use a trusted local fit and its separately retained receipt digest.

    The timing regressors are joblib objects. Never load an untrusted bundle.
    """
    folder = Path(folder)
    receipt = json.loads(checked(folder / "model.json", receipt_sha256))
    if receipt["format"] != FORMAT:
        raise ValueError("Unknown detector version")
    files = receipt["files"]
    bank = folder / "bank.npz"
    if file_sha256(bank) != files[bank.name]:
        raise ValueError("Unexpected instrument bank")

    def arrays(name):
        with np.load(BytesIO(checked(folder / name, files[name])), allow_pickle=False) as archive:
            return dict(archive)

    regressors = joblib.load(BytesIO(checked(folder / "timing.joblib", files["timing.joblib"])))
    return Model(
        arrays("prior.npz"),
        graph.states(arrays("detector.npz")),
        graph.states(arrays("acoustic.npz")),
        regressors,
        bank,
    )


def estimates(o, model):
    return (
        graph.probabilities(o, model.detector, physical=False),
        graph.probabilities(o, model.acoustic, physical=True),
        timing.predict(o, model.timing),
    )


def assign(o, detector, acoustic, when, mono, weight=ACOUSTIC_WEIGHT):
    p = (1 - weight) * detector + weight * acoustic
    scores = p[:, :, 0].copy()
    # The training passages supply no trombone labels. Preserve direct
    # instrument evidence, including for previously absent brass.
    scores[:, 6] = o.support * o.prior[:, 6]
    same = np.minimum(scores, p[:, :, 1])
    same[:, 6] = 0
    start, ends = when
    raw_hold = (o.meta[:, 1] - o.meta[:, 0])[:, None]
    hold = 0.5 * (raw_hold + (ends - start[:, None]))
    return Proposals(
        o.meta,
        o.support,
        o.prior,
        o.present,
        scores,
        same,
        mono,
        start,
        start[:, None] + hold,
    )


def is_mono(views, path, forced):
    if len(views) not in (1, 3, 5):
        raise ValueError("Pass [mix], [mix, down, up] or [mix, left, right, down, up]")
    channels = len(views) == 5 and all(len(v["meta"]) for v in views[1:3])
    return bool(not channels or (near_mono(path) if forced is None else forced))


def join(pieces, mono):
    if not pieces:
        z = np.empty
        return Proposals(
            z((0, 12)),
            z(0),
            z((0, len(PARTS))),
            z((0, 5), bool),
            z((0, NTRAIN)),
            z((0, NTRAIN)),
            mono,
            z(0),
            z((0, NTRAIN)),
        )
    assembled = {
        key: np.concatenate([getattr(piece, key) for piece in pieces])
        for key in vars(pieces[0])
        if key != "mono"
    }
    # Keep the original order of close attacks on a pitch, even across a
    # processing seam. Both shifts together consume at most 80% of the gap.
    meta = assembled["meta"]
    order = np.lexsort((meta[:, 0], meta[:, 2]))
    limit = np.full(len(order), 0.045)
    i, j = order[:-1], order[1:]
    bound = np.where(meta[i, 2] == meta[j, 2], 0.4 * (meta[j, 0] - meta[i, 0]), np.inf)
    limit[i] = np.minimum(limit[i], bound)
    limit[j] = np.minimum(limit[j], bound)
    corrected = meta[:, 0] + np.clip(assembled["starts"] - meta[:, 0], -limit, limit)
    assembled["ends"] += (corrected - assembled["starts"])[:, None]
    assembled["starts"] = corrected
    return Proposals(**assembled, mono=mono)


def propose(views, model, *, audio_path, mono=None):
    """Independent section and second-chair probabilities on the union of observations."""
    single = is_mono(views, audio_path, mono)
    pieces = []
    for o in batches(views, model.prior, audio_path=audio_path, mono=single, bank=model.bank):
        pieces.append(assign(o, *estimates(o, model), single))
    return join(pieces, single)


def detect(
    views,
    model,
    *,
    audio_path,
    mono=None,
    threshold=THRESHOLD,
    duplicate=DUPLICATE,
    additional=False,
    retime=True,
):
    """Return sounding attacks in seconds. Use duplicate=None to omit extra desks."""
    proposal = propose(views, model, audio_path=audio_path, mono=mono)
    return events(
        proposal,
        views[0]["env"],
        threshold=threshold,
        duplicate=duplicate,
        additional=additional,
        retime=retime,
    )
