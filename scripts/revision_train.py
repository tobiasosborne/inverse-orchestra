"""Independent, work-grouped supervision for raw detector candidates."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.provenance import begin_run, verify_run
from experiments.revision.calibration import PENALTY, design, learn
from experiments.revision.challenge import CONTROLS

from .chamber_data import DEVELOPMENT, panels, reference_files
from .chamber_reference import load_reference
from .duet_data import dump
from .revision_raw import ROOT

FIT = Path("runs/revision/folds")
METHODS = ("detector", "residual", *CONTROLS)


def folds(rows):
    for work in sorted({r["work"] for r in rows}):
        targets = [r["files"][0]["sha256"] for r in rows if r["work"] == work]
        training = [r for r in rows if r["work"] != work]
        if set(targets) & {r["files"][0]["sha256"] for r in training}:
            raise ValueError("Overlap between calibration and target works")
        yield sorted(targets), training


def labels(notes, truth):
    """Maximize pitch/onset matches. Break ties in favor of a native row."""
    t = np.array([r["start"] for r in notes])
    p = np.array([r["pitch"] for r in notes])
    extra = np.array([r["source"] < 0 for r in notes])
    q = np.array([n.start for n in truth])
    b = np.array([n.pitch for n in truth])
    y = np.zeros(len(notes))
    for pitch in np.unique(p):
        ix = np.flatnonzero(p == pitch)
        delta = abs(t[ix, None] - q[b == pitch])
        price = np.where(delta <= 0.10000001, delta + 0.105 * extra[ix, None], 1e4)
        i, j = linear_sum_assignment(price)
        y[ix[i[price[i, j] < 1.0]]] = 1
    return y


def one(job):
    raw, dest, targets, rows = job
    examples = {k: [] for k in METHODS}
    valid = []
    for r in rows:
        key = r["files"][0]["sha256"]
        if key in targets:
            raise ValueError("Attempt to read a held-out answer")
        path = raw / "features" / key
        joint = json.loads((path / "joint.json").read_text())
        ref = load_reference(r, DEVELOPMENT, shift_controls=False)
        valid.append(labels(joint["notes"], ref.attacks))
        prior = np.asarray(joint["prior"])
        for method in METHODS:
            d = (
                joint
                if method in {"joint", "detector", "residual"}
                else json.loads((path / (method + ".json")).read_text())
            )
            examples[method].append(design(prior, np.asarray(d["residual"]), method))
    target = np.concatenate(valid)
    folder = dest / targets[0]
    folder.mkdir(parents=True)
    for method in METHODS:
        learn(np.vstack(examples[method]), target, method).save(folder / (method + ".npz"))
    return {
        "targets": targets,
        "training": [r["files"][0]["sha256"] for r in rows],
        "n": len(target),
        "positive": int(sum(target)),
    }


def train(raw, seal, dest, workers):
    files = verify_run(Path.cwd(), raw, seal)
    rows = panels()["dev"]
    runs = list(folds(rows))
    inputs = [
        raw / "seal.json",
        *map(Path, files),
        Path(__file__).relative_to(Path.cwd()),
        Path("experiments/revision/calibration.py"),
        Path("scripts/chamber_reference.py"),
        *(f for r in rows for f in reference_files(r, DEVELOPMENT)),
    ]
    expected = [
        dest / "models" / targets[0] / (method + ".npz")
        for targets, _ in runs
        for method in METHODS
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[*expected, dest / "folds.json"],
        output_dirs=[dest / "models"],
        settings={
            "raw": seal,
            "methods": list(METHODS),
            "ridge": PENALTY,
            "targets": [targets for targets, _ in runs],
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        report = list(
            pool.map(one, [(raw, dest / "models", targets, items) for targets, items in runs])
        )
    dump(dest / "folds.json", report)
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Fits", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_seal")
    parser.add_argument("--raw", type=Path, default=ROOT)
    parser.add_argument("--dest", type=Path, default=FIT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    train(args.raw, args.raw_seal, args.dest, args.workers)
