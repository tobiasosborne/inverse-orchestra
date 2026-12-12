"""Fit the multi-level quartet model with optional final refit, no test observations."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np

from experiments.quartet.accents import structure
from experiments.quartet.council import Choice, Council, relative
from experiments.quartet.models import fit_ranker

from . import quartet_links, quartet_models, quartet_values
from .quartet_data import CACHE, digest, dump
from .quartet_models import candidates
from .quartet_train import read_features, records


def extended(r):
    options, x, y = candidates(r)
    if y.max() < 0.34:
        return None
    extra = structure(read_features(r), options)
    return x, relative(np.column_stack([x, extra])), y


def train(roles):
    basic = quartet_models.train(roles)
    values = quartet_values.train(roles)
    links = quartet_links.train(roles)
    with ProcessPoolExecutor(8) as pool:
        groups = [v for v in pool.map(extended, records(roles)) if v]
    _, extended_x, y = zip(*groups, strict=True)
    strict_x, strict_y = zip(*[(v[0], v[2]) for v in groups if v[2].max() >= 0.62], strict=True)
    print("Ranking examples", len(strict_x), len(extended_x), flush=True)
    ranker = fit_ranker(np.vstack(extended_x), np.concatenate(y))
    return Council(
        basic, ranker, Choice.learn(strict_x, strict_y), Choice.learn(extended_x, y), values, links
    )


def save(refit):
    start = time.monotonic()
    roles = ["train", "dev"] if refit else ["train"]
    model = train(roles)
    path = CACHE / ("final.joblib" if refit else "study.joblib")
    joblib.dump(model, path, compress=2)
    manifest = {
        "sha256": digest(path),
        "inputs": {r["sha256"]: r["reference"] for r in records(roles)},
        "roles": roles,
        "seconds": time.monotonic() - start,
    }
    dump(path.with_suffix(".json"), manifest)
    print("Fitted", path, round(manifest["seconds"], 2), "s", manifest["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    save(parser.parse_args().refit)
