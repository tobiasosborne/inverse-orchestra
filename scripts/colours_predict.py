"""Freeze synthesized responses before opening the public transfer panels."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.colours import Colours
from experiments.colours.material import MANIFEST, ROOT, recordings
from experiments.library import Note, Player
from experiments.provenance import begin_run, verify_run
from scripts.colours_fit import BANK

RUN = ROOT / "challenge"


def command(row):
    return row.instrument, row.pitch, row.velocity, row.short, row.source == "roll"


def tasks():
    return sorted({command(row) for row in recordings(False)})


@lru_cache(maxsize=1)
def model(path):
    return Colours(path)


def render(job):
    bank, request, out = job
    name, pitch, velocity, short, roll = request
    note = Note(name, pitch, 0.0, 0.24 if short else 2.2, velocity, "short" if short else "normal")
    player = Player(name, seed=931)
    rate = (11.5 + 0.15 * (pitch - 48)) if roll else None
    arms = ["fallback", "full"]
    if name == "Timpani":
        arms.extend(["fixed_dynamic", "integer", "fixed_decay"])
    waves = {}
    for kind in arms:
        y = model(bank).tone(note, player, roll_hz=rate, variant=kind)
        if not np.isfinite(y).all() or not np.any(y) or y[0] != 0 or y[-1] != 0:
            raise ValueError(f"Bad synthesis for {kind} {request}")
        waves[kind] = y
    np.savez_compressed(out, **waves)
    return len(waves)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_seal")
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    verify_run(Path.cwd(), args.bank, args.fit_seal)
    jobs = [(args.bank, request, args.run / f"{i:03}.npz") for i, request in enumerate(tasks())]
    inputs = [
        MANIFEST,
        "benchmarks/colours.md",
        Path(__file__),
        "scripts/colours_grade.py",
        "scripts/colours_fit.py",
        *Path("experiments/colours").glob("*.py"),
        *Path("experiments/library").glob("*.py"),
        *Path("symphony/performance").glob("*.py"),
        args.bank / "seal.json",
        args.bank / "pitched.npz",
        args.bank / "drums.npz",
    ]
    frozen = begin_run(
        Path.cwd(),
        args.run,
        inputs=inputs,
        outputs=[out for _, _, out in jobs],
        settings={"fit": args.fit_seal, "commands": tasks(), "seed": 931},
    )
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        signals = sum(pool.map(render, jobs))
    print(
        "commands", len(jobs), "signals", signals, "seconds", round(time.perf_counter() - start, 2)
    )
    print("seal", frozen.seal())


if __name__ == "__main__":
    main()
