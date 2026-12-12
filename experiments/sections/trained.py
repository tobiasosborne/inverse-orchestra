"""Load only locally fitted, independently pinned models for anonymous inference."""

import hashlib
import json
from io import BytesIO
from pathlib import Path

import joblib

from experiments.provenance.sections import load_verified_sections

PROFILE = Path("runs/provenance/sections-bsed-01-10")
RECORD = PROFILE / "training.json"
WEIGHTS = Path("weights/sections.npz")
INITIAL = "435a7141c8e31551be052c1c176ea3c958d15b90cf6b9d188940ae8a87a9fb2d"
FIT = Path("runs/sections/fit")
MODEL = FIT / "classifiers.joblib"
RECEIPT = FIT / "model.json"


def locked(file, digest):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unverified model file {file}")
    return data


def load(digest):
    """Never use this loader with untrusted joblib files or an untrusted digest."""
    report = json.loads(locked(RECEIPT, digest))
    if report["format"] != "section-listener/1":
        raise ValueError("Unknown estimator bundle")
    weights = load_verified_sections(Path.cwd(), RECORD, report["section_record"])
    learners = joblib.load(BytesIO(locked(MODEL, report["classifier"])))
    if set(learners) != {"boost", "forest", "together"}:
        raise ValueError("Missing listener")
    return weights, learners
