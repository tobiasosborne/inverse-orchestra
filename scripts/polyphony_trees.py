"""Fit masked spectrum and detector controls from the same observation cache."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np

from experiments.polyphony.acoustic import Observations
from experiments.polyphony.match import labels
from experiments.polyphony.trees import ARMS, design, fit
from experiments.provenance import begin_run, file_sha256, verify_run
from orchestra.corpus import ANNOTATIONS, reference
from scripts.polyphony_prepare import OBS, variants
from scripts.polyphony_priors import ROOT, panel

TREES = ROOT / "trees"


def examples():
    # Keep the original and downmixed renditions together. Neither can
    # contribute to the first-level fit used to produce its own scores.
    for p in panel("train"):
        y, rows = reference(p)
        for mono, path in enumerate(variants(p)):
            o = Observations.load(path)
            visits = labels(o.meta, y, strength=o.support, desks=[row["part"] for row in rows])
            yield mono, o, visits


def fit_one(kind):
    x, z, y, mono = DATA
    if kind == "stereo":
        x, z, y = x[~mono], z[~mono], y[~mono]
    if kind != "detector":
        x = np.column_stack([x, z])
    model = fit(x, y)
    path = TREES / (kind + ".joblib")
    joblib.dump(model, path, compress=3)
    print(kind, file_sha256(path), flush=True)


def main():
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation_seal")
    args = parser.parse_args()
    verify_run(Path.cwd(), OBS, args.observation_seal)
    files = [
        OBS / "seal.json",
        Path(__file__),
        "experiments/polyphony/trees.py",
        "experiments/polyphony/match.py",
    ]
    for p in panel("train"):
        files.extend([ANNOTATIONS / (p.stem + ".csv"), *variants(p)])
    frozen = begin_run(
        Path.cwd(),
        TREES,
        inputs=files,
        outputs=[TREES / (k + ".joblib") for k in ARMS],
        settings={"observation_seal": args.observation_seal, "variants": ARMS},
    )
    table = []
    for mono, o, visits in examples():
        i, k, x, z = design(o)
        table.append((x, z, visits[i, k], np.full(len(i), bool(mono))))
    DATA = tuple(np.concatenate(col) for col in zip(*table, strict=True))
    del table
    print(DATA[0].shape, DATA[1].shape, np.bincount(DATA[2]), flush=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(fit_one, ARMS))
    print("seal", frozen.seal())


if __name__ == "__main__":
    main()
