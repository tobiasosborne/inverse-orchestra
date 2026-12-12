"""Preserve detector attack decisions while testing the independent section evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run
from experiments.resonance import Detector
from experiments.resonance.observe import BANK
from experiments.resonance.readout import (
    MODELS,
    NAMES,
    VARIANTS,
    allowed,
    evaluate,
    features,
    reconcile,
)
from orchestra.evidence import posteriors
from orchestra.parts import NTRAIN
from scripts.resonance_data import MODES, ROOT, WEIGHTS, cases, load, measure, waveform

DOUBLES = (0.2, 0.28, 0.36, 0.44, 0.55)


def score(d, observations, weights, models):
    real, prior = posteriors(d, weights)
    order = d["instruments"].tolist()
    timbre = d["prob"][:, [order.index(n) for n in NAMES]]
    detector = Detector(real, prior, timbre)
    estimates = {"original": prior[:, :NTRAIN]}
    for mode, e in observations.items():
        mask = allowed(e.notes)
        data = features(e, detector)
        for kind, params in models.items():
            if kind in ("control", "pitch") and mode != "shared":
                continue
            key = kind if kind in ("control", "pitch") else kind + "_" + mode
            q = evaluate(data, params, mask)
            estimates[key] = q if kind in ("wave", "pitch") else reconcile(prior, q)
            if kind in ("control", "fusion"):
                estimates[key + "_guard"] = reconcile(prior, q, conservative=True)
    return real, prior[:, NTRAIN:], estimates


def predict_job(job):
    item, folder, dev = job
    path, _ = item
    with np.load(path) as a:
        d = dict(a)
    observations = load(item) if dev else measure(*item)
    models = {k: dict(np.load(MODELS / (k + ".npz"))) for k in VARIANTS}
    real, other, est = score(d, observations, dict(np.load(WEIGHTS)), models)
    np.savez_compressed(folder / path.name, real=real, other=other, **est)
    return path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=6)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    folder = args.run or ROOT / args.split
    jobs = cases(args.split)
    inputs = [
        *Path("experiments/resonance").glob("*.py"),
        *Path("scripts").glob("resonance_*.py"),
        "benchmarks/resonance.md",
        "benchmarks/resonance-decision.md",
        "experiments/library/features.py",
        "experiments/library/play.py",
        "experiments/provenance/__init__.py",
        *(Path("orchestra") / f"{s}.py" for s in ("evidence", "grade", "corpus", "parts", "train")),
        BANK,
        WEIGHTS,
        *(MODELS / (k + ".npz") for k in VARIANTS),
    ]
    dev = args.split == "dev"
    for path, donor in jobs:
        inputs.extend([path, waveform(path), waveform(donor)])
        if dev:
            inputs.append(ROOT / "features" / path.name)
    freeze = begin_run(
        Path.cwd(),
        folder,
        inputs=inputs,
        outputs=[folder / p.name for p, _ in jobs],
        settings={"split": args.split, "threshold": 0.36, "doubling": DOUBLES, "modes": MODES},
    )
    print("freeze", freeze.freeze_digest, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, name in enumerate(pool.map(predict_job, ((item, folder, dev) for item in jobs)), 1):
            print(i, name, flush=True)
    print("seal", freeze.seal(), flush=True)


if __name__ == "__main__":
    main()
