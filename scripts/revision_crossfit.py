"""Append or remove pitches with the omitted-work calibration and the same clock."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.revision.calibration import Model, apply, decide
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .revision_data import CROSSFIT, DIGEST, _attack
from .revision_raw import ROOT

FIT = Path("runs/revision/folds")
FIT_SEAL = "478b778969b18a080fe32e6af0f1b6cfa76f18482f475b71cf92297baa3cb45e"
DEST = Path("outputs/revision/crossfit")
THRESHOLD = 0.75


def checked_models(fit, seal):
    """Authenticate saved model files without opening their training inputs."""
    if file_sha256(fit / "seal.json") != seal:
        raise ValueError("Unexpected calibration seal")
    receipt = json.loads((fit / "seal.json").read_text())
    if receipt["freeze"] != file_sha256(fit / "freeze.json"):
        raise ValueError("Unexpected calibration freeze")
    for path, h in receipt["outputs"].items():
        if file_sha256(path) != h:
            raise ValueError("Changed calibration model")
    index = json.loads((fit / "folds.json").read_text())
    assigned = {}
    for group in index:
        if set(group["targets"]) & set(group["training"]):
            raise ValueError("Work overlap")
        for key in group["targets"]:
            if key in assigned:
                raise ValueError("Duplicate target")
            assigned[key] = group["targets"][0]
    return assigned, list(map(Path, receipt["outputs"]))


def decisions(score, notes, probabilities, features):
    choices = {k: decide(score, notes, v, THRESHOLD) for k, v in probabilities.items()}
    for k in ("joint", "detector"):
        for t in (0.50, 0.65, 0.85, 0.9):
            choices[f"{k}_{round(t * 100)}"] = decide(score, notes, probabilities[k], t)
    primary = choices["joint"]
    choices["add"] = replace(primary, drop=())
    choices["drop"] = replace(primary, add=())
    # The first experiment's activation criteria provide an additional
    # conservative veto on the data-calibrated changes.
    choices["veto"] = replace(
        primary,
        add=tuple(i for i in primary.add if features[i][0] <= -0.048),
        drop=tuple(i for i in primary.drop if features[i][0] >= -0.005),
    )
    for k, p in probabilities.items():
        if k != "joint":
            choices["match_" + k] = decide(score, notes, p, match=primary)
    return choices


def predict(job):
    key, folder, features, dest, methods = job
    original = CROSSFIT / "predictions" / key
    score = Score.load(original / "unisons/ledger.json")
    clock = Clock.from_dict(
        json.loads((original / "attempt.json").read_text())["clocks"]["chamber"]["selected"]
    )
    doc = json.loads((features / "joint.json").read_text())
    notes = tuple(_attack(n) for n in doc["notes"])
    prior = np.asarray(doc["prior"])
    probabilities = {}
    for arm in methods:
        model = Model.load(folder / (arm + ".npz"))
        if model.method != arm:
            raise ValueError("Mismatched feature arm")
        raw = (
            doc
            if arm in {"detector", "residual", "joint"}
            else json.loads((features / (arm + ".json")).read_text())
        )
        probabilities[arm] = model.score(prior, np.asarray(raw["residual"]))
    choices = decisions(score, notes, probabilities, doc["residual"])
    records = {}
    seen = {((), ()): {"path": "base"}}
    for arm, action in choices.items():
        identity = tuple(sorted(action.add)), tuple(sorted(action.drop))
        if identity not in seen:
            try:
                new = apply(score, notes, action, clock)
                report = edition(new, dest / arm)
                seen[identity] = {
                    "path": arm,
                    "written": report["written"],
                    "attacks": len(new.attacks),
                }
            except Exception as exc:  # noqa: BLE001 - mark every failed score for the grader
                seen[identity] = {"path": arm, "failure": str(exc)}
        records[arm] = {**seen[identity], **asdict(action)}
    dump(
        dest / "report.json",
        {
            "key": key,
            "methods": records,
            "scores": {k: v.tolist() for k, v in probabilities.items()},
        },
    )
    print(key[:9], len(choices["joint"].add), len(choices["joint"].drop), len(seen) - 1, flush=True)


def run(raw, fit, seal, dest, workers):
    assigned, models = checked_models(fit, seal)
    spec = json.loads((fit / "freeze.json").read_text())
    data = verify_run(Path.cwd(), raw, spec["settings"]["raw"])
    methods = spec["settings"]["methods"]
    previous = CROSSFIT / "seal.json"
    if file_sha256(previous) != DIGEST:
        raise ValueError("Changed initial reader")
    validated = json.loads(previous.read_text())["outputs"]
    originals = []
    for k in assigned:
        for name in ("attempt.json", "unisons/ledger.json", "unisons/concert.musicxml"):
            p = CROSSFIT / "predictions" / k / name
            if file_sha256(p) != validated[str(p)]:
                raise ValueError("Changed original prediction")
            originals.append(p)
    inputs = [
        *originals,
        *models,
        *map(Path, data),
        previous,
        fit / "seal.json",
        fit / "freeze.json",
        raw / "seal.json",
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_data.py"),
        Path("scripts/duet_data.py"),
        Path("orchestra/parts.py"),
        Path("orchestra/notation.py"),
        Path("experiments/chamber/length.py"),
        Path("experiments/conductor/clock.py"),
        Path("experiments/provenance/__init__.py"),
    ]
    for folder in ("symphony/engraving", "symphony/expression", "experiments/revision"):
        inputs.extend(sorted(Path(folder).glob("*.py")))
    inputs.extend(
        Path("symphony") / (k + ".py")
        for k in ("placement", "quantize", "desks", "score", "chamber", "transcribe")
    )
    base = dest / "predictions"
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[base / k / "report.json" for k in assigned],
        output_dirs=[base],
        settings={
            "primary": "joint",
            "comparison": "detector",
            "threshold": THRESHOLD,
            "workers": workers,
            "folds": seal,
            "raw": spec["settings"]["raw"],
            "keys": sorted(assigned),
        },
    )
    jobs = [
        (k, fit / "models" / fold, raw / "features" / k, base / k, methods)
        for k, fold in assigned.items()
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(predict, jobs))
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Predictions", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, default=FIT)
    parser.add_argument("--fit-seal", default=FIT_SEAL)
    parser.add_argument("--raw", type=Path, default=ROOT)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.raw, args.fit, args.fit_seal, args.dest, args.workers)
