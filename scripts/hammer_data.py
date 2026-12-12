"""Synthesize randomized calibration duets. Cache complex responses locally."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from experiments.duet.players import RATE
from experiments.hammer.evidence import demodulate, pitches
from experiments.hammer.practice import session

from .bow_play import BANK, renderer
from .duet_data import dump, sha

DATA = Path("runs/hammer")
OUT = Path("outputs/hammer")
SEEDS = {"train": range(3400, 3560), "dev": range(4200, 4216), "test": range(5100, 5132)}


@lru_cache(maxsize=1)
def players():
    torch.set_num_threads(1)
    with np.load(BANK) as f:
        bank = dict(f)
    return bank, renderer(), pitches(bank)


def generate(seed):
    bank, violin, hz = players()
    mono, ref = session(bank, seed, violin if seed % 2 else None)
    z = demodulate(mono, RATE, hz)
    path = DATA / "examples" / f"{seed}.npz"
    answers = DATA / "answers" / f"{seed}.npy"
    np.savez(path, z=z)
    np.save(answers, ref)
    return {
        "features": sha(path),
        "labels": sha(answers),
        "events": len(ref),
        "seconds": len(mono) / RATE,
    }


def make(role):
    target = DATA / (role + ".json")
    if target.exists():
        raise FileExistsError("Keep the original exercises")
    if role == "test" and not (OUT / "freeze.json").exists():
        raise ValueError("Lock both classifiers and thresholds first")
    for d in ("examples", "answers"):
        (DATA / d).mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[role]
    with ProcessPoolExecutor(12) as pool:
        rows = dict(zip(seeds, pool.map(generate, seeds), strict=True))
    dump(target, rows)
    print(
        role,
        len(rows),
        sum(r["events"] for r in rows.values()),
        sum(r["seconds"] for r in rows.values()),
        sha(target),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=SEEDS)
    make(parser.parse_args().role)
