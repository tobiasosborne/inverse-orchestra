"""Combine the original attack inventory and two independent performance probes."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.polyphony import events, load
from experiments.polyphony.detect import FIT, is_mono
from experiments.polyphony.fixed import retime_holds
from experiments.polyphony.pool import windows
from experiments.provenance import file_sha256
from experiments.resonance import calibrate
from experiments.sections import detect as legacy
from experiments.sections import trained
from experiments.sections.views import VIEWS, Views
from orchestra.parts import NTRAIN, PARTS, PERC
from symphony.score import Attack

from .context import proposals
from .trace import Trace, decisions, drum_groups, event_records, transfer

JOINT = "38c22fdf8232729b1d0ff833d05ba1975810351ad64086a28487ec2fde4ebb58"
ALTERNATIVE = "0792f5ff5ce3057835ca570b733edbe2c6a6c7cb4513d05dacd8fa61c0023c49"


@dataclass(frozen=True)
class Evidence:
    joint: tuple[Attack, ...]
    retimed: tuple[Attack, ...]
    alternative: tuple[Attack, ...]
    audit: dict


def dependencies(cache, sha256):
    """Source, model and five cache paths for a freeze. Add the waveform separately."""
    assets = Path("scripts/models.sha256")
    files = [
        assets,
        *(Path(line.split(maxsplit=1)[1]) for line in assets.read_text().splitlines() if line),
        trained.RECORD,
        trained.PROFILE / "refit.npz",
        trained.WEIGHTS,
        trained.RECEIPT,
        trained.MODEL,
        *(
            FIT / name
            for name in (
                "model.json",
                "prior.npz",
                "bank.npz",
                "acoustic.npz",
                "detector.npz",
                "timing.joblib",
            )
        ),
        *(Path("orchestra") / f"{name}.py" for name in ("listen", "parts", "evidence")),
        Path("symphony/score.py"),
        *(cache.path(v, sha256) for v in VIEWS),
    ]
    for package in (
        "orchestral_evidence",
        "polyphony",
        "sections",
        "provenance",
        "library",
        "resonance",
    ):
        files.extend((Path("experiments") / package).glob("*.py"))
    return tuple(sorted({p.resolve().relative_to(Path.cwd()) for p in files}))


def verified(views, path, cache):
    """Bind the caller's arrays to the expected view, waveform and current producer."""
    if len(views) != len(VIEWS):
        raise ValueError("Supply the mixture, two channel slots and two speed views")
    key = file_sha256(path)
    entries = []
    checked = []
    for view, provided in zip(VIEWS, views, strict=True):
        digest = file_sha256(cache.path(view, key))
        expected = cache.load(view, key)
        if expected.keys() != provided.keys() or any(
            x.dtype != provided[k].dtype or not np.array_equal(x, provided[k])
            for k, x in expected.items()
        ):
            raise ValueError(f"{view.name} differs from its verified cache")
        if np.any(np.diff(expected["meta"][:, 0]) < 0):
            raise ValueError("View is not in chronological order")
        entries.append(
            {
                "name": view.name,
                "rows": len(expected["meta"]),
                "key": cache.key(view, key).sha256,
                "file_sha256": digest,
            }
        )
        checked.append(expected)
    return key, entries, checked


def combine(pitched, drums):
    return tuple(sorted([*pitched, *drums], key=lambda a: (a.start, a.pitch, a.chair)))


def primary(blocks):
    weights, model = trained.load(JOINT)
    mix = blocks[0]
    guide = legacy.original(mix, weights)
    drums = [e for e in guide if e.part == PERC]
    if any(len(d["meta"]) for d in blocks):
        first = legacy.infer(blocks, weights, model)
        notes = combine(
            legacy.events(first, mix["env"], method="joint", threshold=0.25, additional=True), drums
        )
    else:
        empty = np.empty((0, NTRAIN))
        first = legacy.Evidence(
            np.empty((0, 12)), np.empty(0), np.empty((0, len(PARTS))), empty, empty, empty, empty
        )
        notes = ()
    trace = Trace(blocks)
    for left, right, subset in windows(blocks, 60, 20):
        trace.add(subset, left, right, 20, weights, joint=True)
    audit = decisions(trace, first, notes, joint=True)
    audit["events"] = event_records(notes, first, joint=True)
    if len(mix["drum"]):
        pitched = legacy.original({**mix, "drum": np.empty((0, 3))}, weights)
        audit["percussion"] = drum_groups(mix["drum"], pitched, drums)
    else:
        audit["percussion"] = []
    return notes, drums, audit


def listen(views, audio_path, *, tuning="neutral", window_s=36, cache=None):
    """Three attack tuples, in seconds and concert pitch, plus a JSON-compatible audit.

    Pass the five verified Views.load blocks in VIEWS order. Only the diagnostic
    waveform branch changes under tuning="recording".
    """
    if tuning not in ("neutral", "recording") or not isinstance(window_s, int) or window_s < 1:
        raise ValueError("Expected neutral or recording tuning and positive integer windows")
    path = Path(audio_path)
    cache = cache or Views()
    key, entries, blocks = verified(views, path, cache)
    joint, drums, first = primary(blocks)
    model = load(ALTERNATIVE)
    mono = is_mono(blocks, path, None)
    estimate = calibrate(path).cents
    cents = 0.0 if tuning == "neutral" else estimate
    offers, trace, extra = proposals(blocks, path, model, mono, window_s, cents)
    alternate = combine(events(offers, blocks[0]["env"], additional=True), drums)
    second = decisions(trace, offers, alternate, joint=False)
    second["events"] = event_records(alternate, offers, joint=False)
    second["added_links"] = extra
    retimed = retime_holds(joint, offers)
    updates, coverage = transfer(joint, retimed, offers)
    coverage.update(joint=len(joint), alternative=len(alternate), unpitched=len(drums))
    if file_sha256(path) != key or any(
        file_sha256(cache.path(view, key)) != entry["file_sha256"]
        for view, entry in zip(VIEWS, entries, strict=True)
    ):
        raise ValueError("Waveform or cached observations changed during analysis")
    audit = {
        "format": "orchestral-evidence/1",
        "audio_sha256": key,
        "seconds": float(blocks[0]["seconds"]),
        "decoded_seconds": float(sf.info(path).duration),
        "cache": entries,
        "models": {"joint": JOINT, "alternative": ALTERNATIVE},
        "sections": [p.name for p in PARTS],
        "rules": {
            "joint": 0.25,
            "alternative": 0.24,
            "second_chair": 0.40,
            "additional": 0.36,
            "suppression_s": 0.067,
            "hold_match_s": 0.035,
        },
        "legend": {
            "A": "selected",
            "D": "two chairs",
            "R": "outside range",
            "L": "below threshold",
            "N": "stronger neighbor",
            "P": "separate percussion path",
        },
        "window_s": window_s,
        "mono": mono,
        "tuning": {
            "mode": tuning,
            "cached": blocks[0]["tuning"].tolist(),
            "estimate_cents": estimate,
            "applied_cents": cents,
        },
        "coverage": coverage,
        "joint": first,
        "retimed": {"events": updates},
        "alternative": second,
    }
    return Evidence(joint, retimed, alternate, audit)
