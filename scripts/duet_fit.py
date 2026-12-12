"""Fit presence, onset and key-release models to mixture and separated evidence."""

import argparse

import joblib
import numpy as np

from experiments.duet.fusion import Player

from .duet_candidates import data, direct_data
from .duet_data import DEV, ROOT, dump, rows, sha
from .duet_metrics import pair
from .duet_reference import reference

MODEL = ROOT / "fusion.joblib"


def targets(candidates, truth):
    result = np.zeros((2, len(candidates), 3))
    for k in range(2):
        voice = truth[truth[:, 3] == k]
        match = pair(voice, candidates, player=False)
        i, j = match.T
        result[k, j, 0] = 1
        result[k, j, 1] = voice[i, 0] - candidates[j, 0]
        result[k, j, 2] = voice[i, 1] - voice[i, 0]
    return result


def train(control=False):
    x, y = [], []
    for record in rows("train"):
        sample = (direct_data if control else data)(record["sha256"])
        x.append(sample["x"])
        y.append(targets(sample["candidates"], reference(DEV, record["id"])))
    x = np.vstack(x)
    y = np.concatenate(y, axis=1)
    print(x.shape, y[:, :, 0].sum(axis=1), flush=True)
    models = [Player.fit(x, v) for v in y]
    dest = ROOT / "direct.joblib" if control else MODEL
    joblib.dump(models, dest, compress=3)
    dump(
        dest.with_suffix(".json"),
        {
            "sha256": sha(dest),
            "inputs": [r["sha256"] for r in rows("train")],
            "candidates": len(x),
        },
    )
    print(sha(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    train(parser.parse_args().control)
