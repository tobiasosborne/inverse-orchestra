"""Fit on other works' late events or export fixed-budget edits without answers."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiments.conductor import Clock
from experiments.phase_fit import VERSION
from experiments.phase_fit.events import METHODS, RATES, evidence
from experiments.provenance import begin_run, verify_run
from experiments.revision.calibration import PENALTY, apply, learn, offered
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .phase_fit_measure import CROSSFIT, LEDGERS, RAW, ROOT, _attack, pinned, sources
from .revision_crossfit import checked_models
from .revision_curve import select

MODELS = ROOT / "folds"
OUT = Path("outputs/phase-fit/edits")
SIDES = ("early", "late")


def data(path, side):
    meta = json.loads((path / (side + ".json")).read_text())
    signals = np.load(path / (side + ".npy"), allow_pickle=False)
    return meta["notes"], np.array(meta["prior"]), signals


def fit_fold(job):
    # This process is strictly for calibration. It never writes an edited score.
    from .chamber_data import DEVELOPMENT
    from .chamber_reference import load_reference
    from .revision_train import labels

    path, targets, rows, folder = job
    x = {k: [] for k in METHODS}
    truth = []
    training = []
    for row in rows:
        key = row["files"][0]["sha256"]
        if key in targets:
            raise ValueError("Work overlap")
        notes, prior, gains = data(path / key, "late")
        ref = load_reference(row, DEVELOPMENT, shift_controls=False)
        truth.append(labels(notes, ref.attacks))
        training.append(key)
        for k in METHODS:
            x[k].append(evidence(prior, gains, k))
    y = np.concatenate(truth)
    arrays = {}
    for k in METHODS:
        fitted = learn(np.vstack(x[k]), y, k)
        for field in ("weights", "center", "scale"):
            arrays[k + "_" + field] = getattr(fitted, field)
    folder.mkdir(parents=True)
    with (folder / "models.npz").open("xb") as file:
        np.savez_compressed(file, version=VERSION, **arrays)
    return {"targets": targets, "training": training, "n": len(y), "true": int(y.sum())}


def common():
    return [
        *sources(),
        Path("scripts/phase_fit_edit.py"),
        *(
            Path("experiments/revision") / (n + ".py")
            for n in ("calibration", "detection", "editor")
        ),
    ]


def train(src, seal, dest, workers):
    from .chamber_data import DEVELOPMENT, panels, reference_files
    from .revision_train import folds

    files = verify_run(Path.cwd(), src, seal)
    rows = panels()["dev"]
    runs = list(folds(rows))
    inputs = [
        *common(),
        *map(Path, files),
        src / "seal.json",
        Path("scripts/revision_train.py"),
        Path("scripts/chamber_reference.py"),
        *(p for r in rows for p in reference_files(r, DEVELOPMENT)),
    ]
    jobs = [
        (src / "predictions", keys, training, dest / "models" / keys[0]) for keys, training in runs
    ]
    intent = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "folds.json", *(j[-1] / "models.npz" for j in jobs)],
        output_dirs=[dest / "models"],
        settings={
            "raw": seal,
            "train": "other works, late events only",
            "methods": METHODS,
            "ridge": PENALTY,
            "targets": [k for k, _ in runs],
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        report = list(pool.map(fit_fold, jobs))
    dump(dest / "folds.json", report)
    h = intent.seal()
    verify_run(Path.cwd(), dest, h)
    print("Fits", h, flush=True)


def probability(model, prior, gains, k):
    if str(model["version"]) != VERSION:
        raise ValueError("Wrong phase reader")
    matrix = evidence(prior, gains, k)

    def array(name):
        return model[k + "_" + name]

    x = ((matrix - array("center")) / array("scale")).clip(-5, 5)
    w = array("weights")
    p = expit(w[0] + x @ w[1:])
    if not np.isfinite(p).all():
        raise ValueError("Invalid probabilities")
    return p


def predict(job):
    key, folder, features, dest = job
    base = LEDGERS / key
    score = Score.load(base / "unisons/ledger.json")
    clock = Clock.from_dict(
        json.loads((base / "attempt.json").read_text())["clocks"]["chamber"]["selected"]
    )
    report = {}
    for side in SIDES:
        obs, prior, gains = data(features, side)
        notes = tuple(_attack(n) for n in obs)
        add, drop = offered(score, notes)
        seen = {((), ()): {"path": "base"}}
        actions = {}
        with np.load(folder / "models.npz", allow_pickle=False) as model:
            scores = {k: probability(model, prior, gains, k) for k in METHODS}
        for k, p in scores.items():
            action = select(add, drop, p, RATES)
            for name, change in ((k, replace(action, drop=())), ("mix_" + k, action)):
                ids = (tuple(sorted(change.add)), tuple(sorted(change.drop)))
                if ids not in seen:
                    path = side + "-" + name
                    try:
                        new = apply(score, notes, change, clock)
                        result = edition(new, dest / path)
                        seen[ids] = {"path": path, "written": result["written"]}
                    except Exception as exc:  # noqa: BLE001 - mark and grade each failure
                        seen[ids] = {"path": path, "failure": str(exc)}
                actions[name] = {**seen[ids], **asdict(change)}
        report[side] = {
            "actions": actions,
            "scores": {k: p.tolist() for k, p in scores.items()},
            "offer": add,
            "deletable": drop,
        }
    dump(dest / "report.json", report)
    print(key[:9], *[len(report[s]["actions"]["signed"]["add"]) for s in SIDES], flush=True)


def write(raw, models, seal, dest, workers):
    mapping, coefficients = checked_models(models, seal)
    raw_seal = json.loads((models / "freeze.json").read_text())["settings"]["raw"]
    estimates = verify_run(Path.cwd(), raw, raw_seal)
    baseline = pinned(
        CROSSFIT,
        [
            LEDGERS / k / name
            for k in mapping
            for name in ("attempt.json", "unisons/ledger.json", "unisons/concert.musicxml")
        ],
    )
    inputs = [
        *common(),
        *coefficients,
        *map(Path, estimates),
        *baseline,
        raw / "seal.json",
        models / "seal.json",
        Path("scripts/revision_curve.py"),
        Path("scripts/revision_crossfit.py"),
        Path("orchestra/notation.py"),
        Path("experiments/chamber/length.py"),
        Path("experiments/conductor/clock.py"),
        *(
            Path("symphony") / (k + ".py")
            for k in ("placement", "quantize", "desks", "chamber", "transcribe")
        ),
    ]
    for folder in ("symphony/engraving", "symphony/expression"):
        inputs.extend(sorted(Path(folder).glob("*.py")))
    output = dest / "predictions"
    intent = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[output / k / "report.json" for k in mapping],
        output_dirs=[output],
        settings={
            "primary": "signed insertions",
            "control": "blind",
            "secondary": "add and remove",
            "sides": SIDES,
            "methods": METHODS,
            "rates": RATES,
            "raw": raw_seal,
            "models": seal,
        },
    )
    jobs = [
        (k, models / "models" / fold, raw / "predictions" / k, output / k)
        for k, fold in mapping.items()
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(predict, jobs))
    h = intent.seal()
    verify_run(Path.cwd(), dest, h)
    print("Editions", h, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "write"))
    parser.add_argument("seal", help="SHA-256 of raw seal for training, or model seal for writing")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    if args.stage == "train":
        train(args.raw, args.seal, args.models, args.workers)
    else:
        write(args.raw, args.models, args.seal, args.dest, args.workers)
