"""Measure fine structure on the ten allowed development mixes and seal the features."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.beating import NAMES, measure
from experiments.chamber.listening import Listening
from experiments.provenance import begin_run, verify_run

from .chamber_data import panels, waveform
from .duet_data import dump

ALLOWED = Path("runs/chamber/dev.json")


def development():
    allowed = set(json.loads(ALLOWED.read_text()))
    rows = panels()["dev"]
    if {r["files"][0]["sha256"] for r in rows} != allowed or len(rows) != 10:
        raise ValueError("Unexpected development roster")
    return rows


def extract(job):
    wav, key, out = job
    read = time.monotonic()
    bank = Listening()
    item = bank.bank.key(wav)
    if item.audio_sha256 != key:
        raise ValueError("Changed development recording")
    d = bank.bank.load(item)
    if d is None:
        raise FileNotFoundError("Prepare development Listening observations first")
    start = time.monotonic()
    x = measure(wav, d["notes"])
    elapsed = time.monotonic() - start
    with out.open("xb") as file:
        np.savez_compressed(file, notes=d["notes"], local=d["local"], x=x, names=NAMES)
    return {
        "notes": len(x),
        "elapsed": elapsed,
        "load": start - read,
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def run(dest, workers):
    bank = Listening()
    inputs = [
        ALLOWED,
        Path(__file__),
        Path("experiments/chamber/listening.py"),
        *Path("experiments/beating").glob("*.py"),
    ]
    jobs = []
    for row in development():
        key = row["files"][0]["sha256"]
        path = waveform(row)
        inputs.extend((path, bank.bank.path(bank.bank.key(path))))
        jobs.append((path, key, dest / (key + ".npz")))
    spec = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "resources.json", *(job[-1] for job in jobs)],
        settings={
            "workers": workers,
            "columns": NAMES,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        stats = list(pool.map(extract, jobs))
    dump(dest / "resources.json", {"seconds": time.monotonic() - start, "jobs": stats})
    seal = spec.seal()
    verify_run(Path.cwd(), dest, seal)
    print(
        "Feature seal",
        seal,
        "summed worker wall seconds in measure",
        sum(r["elapsed"] for r in stats),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = p.parse_args()
    run(args.out, args.workers)
