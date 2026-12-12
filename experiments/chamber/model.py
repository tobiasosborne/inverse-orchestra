"""Portable arrays only. Authenticate the whole listener before decoding."""

import hashlib
from io import BytesIO

import numpy as np

from experiments.beating import NAMES
from experiments.library.play import Library
from experiments.portfolio.exercises import SECTIONS

from .continuity import Linear
from .read import Reader

FORMAT = "inverse-orchestra/chamber-1"
HEADS = ("link", "note", "second")
FEATURES = {"link": 45, "note": 56, "second": 42 + len(NAMES)}


def pack(models, donor, timbre, bank_digest):
    if set(models) != set(HEADS):
        raise ValueError("Incomplete chamber model")
    return {
        "format": np.array(FORMAT),
        "beating": np.array(NAMES),
        "bank": np.array(bank_digest),
        "donor": np.asarray(donor, np.float32),
        "timbre": np.asarray(timbre, float),
        **{name: np.array([models[name].bias, *models[name].weights]) for name in HEADS},
    }


def load(path, digest, *, bank=None):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unverified chamber listener")
    bank = bank or Library()
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        if (
            str(data["format"]) != FORMAT
            or tuple(data["beating"]) != tuple(NAMES)
            or str(data["bank"]) != bank.digest
        ):
            raise ValueError("Incorrect feature or bank version")
        arrays = {k: data[k] for k in (*HEADS, "donor", "timbre")}
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Nonfinite chamber parameters")
    if arrays["donor"].shape != (128, len(SECTIONS), 269) or arrays["timbre"].shape != (
        len(SECTIONS),
        303,
    ):
        raise ValueError("Invalid tone profiles")
    if any(arrays[k].shape != (FEATURES[k] + 1,) for k in HEADS):
        raise ValueError("Invalid chamber coefficient dimensions")
    models = {k: Linear(tuple(arrays[k][1:]), float(arrays[k][0])) for k in HEADS}
    return Reader(models, bank, arrays["donor"], arrays["timbre"])
