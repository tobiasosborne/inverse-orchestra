"""Apply a section correction to sealed evidence. Never open benchmark answer files."""

import argparse
import json
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.part_motion.links import Track
from experiments.part_motion.predict import ARMS, predict
from experiments.provenance import _atomic_file, _read_record, begin_run, file_sha256, verify_run

EVIDENCE = Path("runs/section-headroom/first")
PIN = "1897dc9bff11e2e08d290a7e064d6a682fd6f8e5a207385609b978e74645943d"
FIT = Path("runs/part-motion/fit")
PREDICTED = Path("outputs/part-motion/first")


def sources():
    return [
        Path(__file__),
        "benchmarks/part-motion.md",
        "experiments/part_motion/__init__.py",
        "experiments/part_motion/links.py",
        "experiments/part_motion/predict.py",
        "experiments/provenance/__init__.py",
        "experiments/sections/detect.py",
        "orchestra/parts.py",
    ]


def info(**other):
    return {
        "stage": "exposed development",
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "versions": {k: version(k) for k in ("numpy", "scipy")},
        **other,
    }


def panel():
    files = verify_run(Path.cwd(), EVIDENCE, PIN)
    keys = json.loads((EVIDENCE / "freeze.json").read_bytes())["settings"]["keys"]
    paths = [EVIDENCE / "tables" / f"{k}.npz" for k in keys]
    if len(set(keys)) != 32 or len(keys) != 32 or set(map(str, paths)) != set(files):
        raise ValueError("Unexpected acoustic evidence")
    return paths


def run(fit, seal, out):
    paths = panel()
    model = fit / "model.json"
    frozen = _read_record(fit / "seal.json", seal)
    if frozen["outputs"] != {str(model): file_sha256(model)}:
        raise ValueError("Different fitted model")
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *sources(),
            EVIDENCE / "seal.json",
            EVIDENCE / "freeze.json",
            fit / "seal.json",
            model,
            *paths,
        ],
        outputs=[out / p.name for p in paths],
        settings=info(
            evidence=PIN, fit=seal, controls=ARMS, primary="both", keys=[p.stem for p in paths]
        ),
    )
    bundle = json.loads(model.read_bytes())
    for path in paths:
        with np.load(path, allow_pickle=False) as d:
            track = Track(d["meta"], d["support"], d["single_scores"])
            results = predict(bundle, track, d["single"], d["three_scores"], d["three"])
        with _atomic_file(out / path.name) as f:
            np.savez_compressed(f, **results)
    digest = lock.seal()
    verify_run(Path.cwd(), out, digest)
    print("Forecast seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_seal")
    p.add_argument("--fit", type=Path, default=FIT)
    p.add_argument("--out", type=Path, default=PREDICTED)
    args = p.parse_args()
    run(args.fit, args.fit_seal, args.out)
