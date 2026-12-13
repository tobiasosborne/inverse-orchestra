"""Generate comparisons from existing ledgers and frozen aggregate controls only."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.visiting.catalogue import (
    FORECAST,
    LENGTH,
    PAIRS,
    PREROLL,
    PROFILES,
    checked,
    intervals,
    materials,
    models,
    sources,
)
from experiments.visiting.model import RATE, Profile
from experiments.visiting.play import perform, players
from experiments.visiting.variants import controls
from symphony.score import Score


def responses(score, start, conditions):
    if start < PREROLL:
        raise ValueError("Insufficient preceding context")
    take = {}
    cache = {}
    for name, p in conditions.items():
        key = p.ensemble.gesture
        if key not in cache:
            cache[key] = players(score, p, start - PREROLL, start + LENGTH)
        x = perform(cache[key], p)[PREROLL * RATE :].copy()
        if x.shape != (LENGTH * RATE, 2) or not np.isfinite(x).all():
            raise ValueError(f"Corrupt output for {name}")
        take[name] = x
    return take


def wave_hash(x):
    return hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()


def generate(job):
    path, piece, take, start, conditions = job
    _, ledger = materials(piece, take)
    predictions = responses(Score.load(ledger), start, conditions)
    with path.open("xb") as f:
        np.savez(f, **predictions)
    print(path, flush=True)
    return {
        "piece": piece,
        "take": take,
        "start": start,
        "file": path.name,
        "waves": {k: wave_hash(y) for k, y in predictions.items()},
    }


def predict(args):
    verify_run(Path.cwd(), args.profiles, args.fit_seal)
    paths = {name: args.profiles / f"{name}-full.json" for name in PAIRS}
    studios = {name: args.profiles / f"{name}-studio.json" for name in PAIRS}
    panel = {}
    for name, other in (PAIRS, PAIRS[::-1]):
        panel[name] = controls(
            Profile.load(paths[name]), Profile.load(paths[other]), Profile.load(studios[name])
        )
    jobs = [
        (args.out / f"{piece}-{take}-{start:03d}.npz", piece, take, start, panel[take])
        for piece, take, start in intervals(args.development)
    ]
    ledgers = {materials(piece, take)[1] for _, piece, take, _, _ in jobs}
    index = args.out / "waves.json"
    frozen = begin_run(
        Path.cwd(),
        args.out,
        inputs=[
            Path(__file__),
            "scripts/visiting_grade.py",
            *sources(),
            *models(),
            args.profiles / "seal.json",
            *paths.values(),
            *studios.values(),
            *[checked(v) for v in ledgers],
        ],
        outputs=[index, *[j[0] for j in jobs]],
        settings={
            "fit_seal": args.fit_seal,
            "development": args.development,
            "methods": list(panel[PAIRS[0]]),
        },
    )
    with ProcessPoolExecutor(args.workers) as pool:
        manifest = list(pool.map(generate, jobs))
    with index.open("x") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    seal = frozen.seal()
    verify_run(Path.cwd(), args.out, seal)
    print("Waveform seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_seal")
    parser.add_argument("--profiles", type=Path, default=PROFILES)
    parser.add_argument("--out", type=Path, default=FORECAST)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    predict(parser.parse_args())
