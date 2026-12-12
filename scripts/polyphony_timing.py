"""Train two small timing regressions, without reference features at prediction time."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.polyphony.acoustic import Observations
from experiments.polyphony.match import TOLERANCE
from experiments.polyphony.timing import features
from experiments.polyphony.trees import eligible
from experiments.provenance import begin_run, verify_run
from orchestra.corpus import ANNOTATIONS, reference
from scripts.polyphony_prepare import OBS, variants
from scripts.polyphony_priors import ROOT, panel

TIMING = ROOT / "timing"


def targets(o, ref):
    # Same per-pitch bipartite correspondence as match.labels. One release
    # estimate for all desks of a section at an annotated onset.
    start = np.full(len(o.meta), np.nan)
    duration = np.full((len(o.meta), 12), np.nan)
    for p in np.intersect1d(o.meta[:, 2], ref[:, 2]):
        ids = np.flatnonzero(o.meta[:, 2] == p)
        notes = ref[ref[:, 2] == p]
        stamps = np.unique(notes[:, 0])
        delta = np.abs(stamps[:, None] - o.meta[ids, 0])
        cost = (delta / 0.1) ** 2 + 0.45 * (1 - o.support[ids].clip(0, 1))
        cost[delta > TOLERANCE] = 4
        pairs = np.column_stack([cost, np.full((len(stamps), len(stamps)), 1.6)])
        for r, c in zip(*linear_sum_assignment(pairs), strict=True):
            if c >= len(ids):
                continue
            j = ids[c]
            same = notes[notes[:, 0] == stamps[r]]
            start[j] = stamps[r] - o.meta[j, 0]
            for k in np.unique(same[:, 3]):
                hold = np.median(same[same[:, 3] == k, 1]) - stamps[r]
                if hold > 0.02:
                    duration[j, int(k)] = np.log(hold / (o.meta[j, 1] - o.meta[j, 0]))
    return start, duration[eligible(o.meta)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation_seal")
    args = parser.parse_args()
    verify_run(Path.cwd(), OBS, args.observation_seal)
    files = [
        OBS / "seal.json",
        Path(__file__),
        "experiments/polyphony/timing.py",
        "experiments/polyphony/trees.py",
        "experiments/polyphony/match.py",
    ]
    dest = TIMING / "model.joblib"
    for p in panel("train"):
        files.extend([ANNOTATIONS / (p.stem + ".csv"), *variants(p)])
    frozen = begin_run(
        Path.cwd(),
        TIMING,
        inputs=files,
        outputs=[dest],
        settings={"observations": args.observation_seal},
    )
    values = {"start": [], "hold": []}
    for path in panel("train"):
        ref = reference(path)[0]
        for f in variants(path):
            o = Observations.load(f)
            for key, x, y in zip(values, features(o), targets(o, ref), strict=True):
                keep = np.isfinite(y)
                values[key].append((x[keep], y[keep]))
    models = {}
    for key, rows in values.items():
        x, y = (np.concatenate(v) for v in zip(*rows, strict=True))
        print(key, len(y), np.quantile(y, [0.05, 0.5, 0.95]), flush=True)
        models[key] = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=12,
            min_samples_leaf=65,
            l2_regularization=4,
            early_stopping=False,
            random_state=2026,
        ).fit(x, y)
    joblib.dump(models, dest, compress=3)
    print("seal", frozen.seal())


if __name__ == "__main__":
    main()
