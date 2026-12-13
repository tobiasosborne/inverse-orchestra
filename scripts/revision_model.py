"""Refit optional raw proposal heads on all ten development recordings for future use."""

import argparse
from pathlib import Path

from experiments.provenance import begin_run, verify_run

from .chamber_data import DEVELOPMENT, panels, reference_files
from .revision_splits import RAW_SEAL
from .revision_train import METHODS, ROOT, one

DEST = Path("runs/revision/refit")


def refit(src, seal, dest):
    checked = verify_run(Path.cwd(), src, seal)
    training = panels()["dev"]
    files = [
        *map(Path, checked),
        src / "seal.json",
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_train.py"),
        Path("experiments/revision/calibration.py"),
        Path("scripts/chamber_reference.py"),
        *(f for row in training for f in reference_files(row, DEVELOPMENT)),
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=files,
        outputs=[dest / "all" / (k + ".npz") for k in METHODS],
        settings={
            "targets": [],
            "calibration": [r["files"][0]["sha256"] for r in training],
            "scope": "All development labels; no evaluation of this fit",
        },
    )
    info = one((src, dest, ["all"], training))
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Training rows", info["n"], "positive", info["positive"])
    print("Refit", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT)
    parser.add_argument("--seal", default=RAW_SEAL)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    refit(args.features, args.seal, args.dest)
