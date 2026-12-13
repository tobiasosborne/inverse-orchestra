"""Fit omitted-work onset reset models with no learned assignment features."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.revision.calibration import PENALTY, learn
from experiments.revision.splits import METHODS, matrix

from .chamber_data import DEVELOPMENT, panels, reference_files
from .chamber_reference import load_reference
from .duet_data import dump
from .revision_splits import DEST
from .revision_train import folds, labels

SEAL = "b67ce6f856cf396ebcc349b503ffbea8715914de7ec1b34ea6fa2a0d7b1f0445"
MODELS = Path("runs/revision/reset")


def target(d, attacks):
    primary = d["base"]
    proposed = [
        {"start": q["time"], "pitch": primary[q["source"]]["pitch"], "source": -1}
        for q in d["proposals"]
    ]
    return labels([*primary, *proposed], attacks)[len(primary) :]


def train(job):
    folder, output, keys, training = job
    x = {k: [] for k in METHODS}
    labels = []
    for row in training:
        key = row["files"][0]["sha256"]
        if key in keys:
            raise ValueError("Cross-work overlap")
        d = json.loads((folder / (key + ".json")).read_text())
        ref = load_reference(row, DEVELOPMENT, shift_controls=False)
        labels.append(target(d, ref.attacks))
        for k in METHODS:
            x[k].append(matrix(d, k))
    y = np.concatenate(labels)
    output.mkdir(parents=True)
    for k in METHODS:
        learn(np.vstack(x[k]), y, k).save(output / (k + ".npz"))
    return {
        "targets": keys,
        "training": [v["files"][0]["sha256"] for v in training],
        "n": len(y),
        "positive": int(y.sum()),
    }


def run(src, seal, dest, workers):
    files = verify_run(Path.cwd(), src, seal)
    rows = panels()["dev"]
    runs = list(folds(rows))
    inputs = [
        src / "seal.json",
        *map(Path, files),
        Path(__file__).relative_to(Path.cwd()),
        Path("experiments/revision/calibration.py"),
        Path("experiments/revision/splits.py"),
        Path("scripts/chamber_reference.py"),
        Path("scripts/revision_train.py"),
        *(f for r in rows for f in reference_files(r, DEVELOPMENT)),
    ]
    expected = [
        dest / "models" / keys[0] / (method + ".npz") for keys, _ in runs for method in METHODS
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
            "targets": [keys for keys, _ in runs],
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        report = list(
            pool.map(
                train,
                [
                    (src / "features", dest / "models" / keys[0], keys, items)
                    for keys, items in runs
                ],
            )
        )
    dump(dest / "folds.json", report)
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Fits", digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEST)
    parser.add_argument("--seal", default=SEAL)
    parser.add_argument("--dest", type=Path, default=MODELS)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.features, args.seal, args.dest, args.workers)
