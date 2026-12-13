"""Fit averaged vowel resonances and vibrato statistics from declared training singers."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.cantabile.analysis import measure, source_wave
from experiments.cantabile.learn import fit
from experiments.cantabile.source import DEV, HOME, TEST
from experiments.cantabile.voice import Voice
from experiments.provenance import begin_run, file_sha256, verify_run

TRAIN = HOME / "train"
TRAIN_SEAL = "d1595471e11e51fffb2ba7b6fd0e01df0ee92986061447762904e54f87dbbf7f"
SETTINGS = {"width": 3.0, "blend": 0.62}


def observations(job):
    folder, row = job
    return row, measure(source_wave(folder / "wav" / row["path"]))


def train(dest, pilot, workers):
    verify_run(Path.cwd(), TRAIN, TRAIN_SEAL)
    rows = json.loads((TRAIN / "index.json").read_text())
    if any(r["singer"] in TEST for r in rows):
        raise ValueError("Held singer in training")
    if pilot:
        rows = [r for r in rows if r["singer"] not in DEV]
    path = dest / "voice.npz"
    report = dest / "support.json"
    frozen = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            Path(__file__),
            "benchmarks/cantabile.md",
            TRAIN / "seal.json",
            TRAIN / "index.json",
            *[
                Path("experiments/cantabile") / (k + ".py")
                for k in ("source", "analysis", "learn", "voice")
            ],
        ],
        outputs=[path, report],
        settings={"training": TRAIN_SEAL, "fit": SETTINGS, "pilot": pilot},
    )
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(observations, [(TRAIN, r) for r in rows], chunksize=3))
    summary = fit(data, path, SETTINGS)
    signature = file_sha256(path)
    model = Voice(path, signature)
    if not np.all(np.isfinite(model.body)):
        raise ValueError("Invalid fit")
    summary.update(
        {
            "sha256": signature,
            "voiced_frames": sum(s.active for _, s in data),
            "steady_frames": sum(s.usable for _, s in data),
            "no_stable_pitch": [r["sha256"] for r, s in data if not s.usable],
        }
    )
    with report.open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    verify_run(Path.cwd(), TRAIN, TRAIN_SEAL)
    seal = frozen.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Support", summary)
    print("Model", signature, "seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    args = parser.parse_args()
    train(args.out or HOME / ("pilot" if args.pilot else "bank"), args.pilot, args.workers)
