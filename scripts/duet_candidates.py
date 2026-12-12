"""Combine frozen mix and source views without seeing instrument labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.duet import events

from .duet_data import CACHE, ROOT, rows, sha
from .duet_energy import ENERGY
from .duet_listen import MODEL, SPLIT

CANDIDATES = ROOT / "candidates"


def sources(key):
    files = (CACHE / (key + ".npz"), SPLIT / (key + ".npz"), ENERGY / (key + ".npz"))
    loaded = []
    for f in files:
        with np.load(f) as z:
            feed = dict(z)
        if str(feed["sha256"]) != key or ("model" in feed and str(feed["model"]) != sha(MODEL)):
            raise ValueError(f"Stale features {f}")
        loaded.append(feed)
    return loaded


def generate(key):
    d, s, energy = sources(key)
    x, events_in = events.evidence(d, s, energy["levels"])
    path = CANDIDATES / (key + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x=x,
        candidates=events_in,
        sha256=key,
        version=sha(Path(events.__file__)),
        **events.simple(d, s),
    )
    return len(events_in)


def data(key):
    with np.load(CANDIDATES / (key + ".npz")) as z:
        if str(z["sha256"]) != key or str(z["version"]) != sha(Path(events.__file__)):
            raise ValueError("Invalid cached event table")
        return dict(z)


def direct_data(key):
    with np.load(CACHE / (key + ".npz")) as f:
        if str(f["sha256"]) != key:
            raise ValueError("Changed audio")
        x, proposed = events.evidence(dict(f))
    return {"x": x, "candidates": proposed}


def prepare(roles):
    keys = [r["sha256"] for role in roles for r in rows(role)]
    with ProcessPoolExecutor(4) as pool:
        counts = list(pool.map(generate, keys))
    print(len(keys), "clips", sum(counts), "candidates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("train", "dev", "test"))
    prepare(parser.parse_args().roles)
