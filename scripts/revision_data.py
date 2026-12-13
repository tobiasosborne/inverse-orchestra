"""Authenticated anonymous input packages for the ten URMP development takes."""

import json
from pathlib import Path

import soundfile as sf
import soxr

from experiments.chamber.listening import PASSES, Listening
from experiments.conductor import Clock
from experiments.provenance import file_sha256
from experiments.revision.tone import RATE
from symphony.score import Attack, Chair, Score

from .chamber_data import panels, waveform

CROSSFIT = Path("outputs/chamber/crossfit")
DIGEST = "ec7a6c282758118c095e32253ebb9b1e69aab5c9b692543949dd7db0b2172c6b"
OPINIONS = ("independent", "lines", "shared", "trajectory", "portfolio", "opening")


def panel():
    """Only these anonymous waveform digests are permitted."""
    rows = panels()["dev"]
    return {r["files"][0]["sha256"]: waveform(r) for r in rows}


def paths(key, wav, listener):
    original = CROSSFIT / "predictions" / key
    receipt = CROSSFIT / "seal.json"
    if file_sha256(receipt) != DIGEST:
        raise ValueError("Changed original prediction seal")
    sealed = json.loads(receipt.read_text())["outputs"]
    originals = [
        original / name
        for name in (
            "events.json",
            "attempt.json",
            "unisons/ledger.json",
            "unisons/concert.musicxml",
        )
    ]
    if any(file_sha256(p) != sealed[str(p)] for p in originals):
        raise ValueError("Changed cross-fitted predictions")
    cache = listener.bank.key(wav)
    if cache.audio_sha256 != key:
        raise ValueError("Wrong audio")
    inputs = [
        wav,
        *originals,
        listener.bank.path(cache),
        *[listener.views.path(v, key) for v in PASSES],
    ]
    if any(not p.is_file() for p in inputs):
        raise FileNotFoundError("This study uses existing Listening passes only")
    return inputs


def _attack(x):
    return Attack(**{**x, "chair": Chair(**x["chair"])})


def read(key, wav, listener=None):
    """No acquisition, named metadata, grading files or scores from other works."""
    listener = listener or Listening()
    paths(key, wav, listener)
    original = CROSSFIT / "predictions" / key
    score = Score.load(original / "unisons/ledger.json")
    record = json.loads((original / "attempt.json").read_text())
    clock = Clock.from_dict(record["clocks"]["chamber"]["selected"])
    predictions = json.loads((original / "events.json").read_text())
    if tuple(map(_attack, predictions["unisons"])) != score.attacks:
        raise ValueError("Attack list and original edition disagree")
    d = listener.read(wav, key)
    evidence = {"observed": d["observed"]}
    evidence["alternatives"] = tuple(tuple(map(_attack, predictions[k])) for k in OPINIONS)
    blocks = []
    for view in PASSES:
        data = listener.views.load(view, key)
        blocks.append({k: data[k] for k in ("meta", "repair", "prob", "instruments")})
    evidence["views"] = tuple(blocks)
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = soxr.resample(x.mean(1), sr, RATE, quality="HQ")
    evidence["seconds"] = len(y) / RATE
    return score, y, evidence, clock
