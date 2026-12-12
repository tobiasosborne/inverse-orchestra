"""Generate supervised examples using only the development portion of QuartSet."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.quartet import clock

from .quartet_data import CACHE, FEATURES, digest, items
from .quartet_reference import NAMES, development


def records(roles):
    seen = set()
    for role in roles:
        for record in items(role):
            if record["sha256"] not in seen:
                yield record
            seen.add(record["sha256"])


def read_features(rec):
    key = rec["sha256"]
    with np.load(FEATURES / (key + ".npz")) as f:
        d = dict(f)
    if str(d["sha256"]) != key:
        raise ValueError("Mismatched acoustic features")
    return d


def targets(ref):
    labels = np.array(
        [
            [float(t), float(t + dur), p, i]
            for i, name in enumerate(NAMES)
            for t, dur, p, *_ in ref[name]["notes"]
        ]
    )
    bars = ref[NAMES[0]]["bars"]
    return labels, tuple(map(int, bars[0][0].split("/"))), len(bars), float(sum(b[2] for b in bars))


def clock_examples(rec):
    key = rec["sha256"]
    dest = CACHE / "paths" / (key + ".npz")
    if not (FEATURES / (key + ".npz")).is_file():
        raise FileNotFoundError(key)
    version = digest(Path(clock.__file__)) + digest(Path(__file__)) + rec["reference"]
    if dest.exists():
        with np.load(dest) as f:
            if str(f["version"]) == version:
                return
    d = read_features(rec)
    options, x = clock.features(d)
    truth, meter, count, length = targets(development(rec))
    matrix = d["meta"][clock.attacks(d)]

    def merit(path):
        good = path.bars == count and path.meter == meter
        extent = path.length == length and path.bars == count
        if not (good or extent):
            return 0.0
        # This is a label, never a feature. Prefer paths that align individual attacks.
        t = path.position(matrix[:, 0])
        delta = np.where(matrix[:, 2, None] == truth[:, 2], abs(t[:, None] - truth[:, 0]), np.inf)
        support = np.exp(-0.5 * (delta.min(axis=0) / 0.115) ** 2).mean()
        return (0.3 + 0.7 * support) * (1.0 if good else 0.60)

    values = np.array([merit(path) for path in options])
    dest.parent.mkdir(parents=True, exist_ok=True)
    spec = np.array([[*p.meter, p.bars, len(p.times) - 1] for p in options])
    times = {f"n{len(p.times) - 1}": p.times for p in options}
    np.savez_compressed(
        dest, version=version, x=x, y=values, grid=spec, truth=[*meter, count, length], **times
    )


def build(roles):
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(clock_examples, records(roles)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["paths"])
    args = parser.parse_args()
    build(["train", "dev"])
