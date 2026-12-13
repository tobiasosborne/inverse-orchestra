"""Reference-free acoustic features for the work-grouped second experiment."""

import argparse
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import soundfile as sf
import soxr

from experiments.chamber.listening import PASSES, Listening
from experiments.provenance import begin_run, verify_run
from experiments.revision.challenge import CONTROLS
from experiments.revision.detection import propose, residuals
from experiments.revision.tone import RATE

from .duet_data import dump
from .revision_data import panel
from .revision_paired import script_files

ROSTERS = Path("runs/chamber/dev.json")
ROOT = Path("runs/revision/raw")


def load(wav, key, roster, listen=None):
    listen = listen or Listening()
    if listen.bank.load(listen.bank.key(wav)) is None:
        raise FileNotFoundError("Expected complete previous listening passes")
    raw = listen.read(wav, key)
    blocks = [listen.views.load(v, key) for v in PASSES]
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = soxr.resample(x.mean(1), sr, RATE, quality="HQ")
    return propose(raw, blocks, roster, len(y) / RATE), y


def compute(job):
    wav, key, roster, dest, arm = job
    start = time.monotonic()
    pool, y = load(wav, key, roster)
    values = residuals(y, pool, arm)
    record = {
        "residual": values.tolist(),
        "elapsed_s": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if arm == "joint":
        record.update(
            notes=[asdict(n) for n in pool.trials], cut=pool.cut, prior=pool.evidence.tolist()
        )
    dump(dest / key / (arm + ".json"), record)


def run(dest, workers):
    roster = json.loads(ROSTERS.read_text())
    data = panel()
    if set(roster) != set(data):
        raise ValueError("Unexpected acoustic inputs")
    listen = Listening()
    inputs = [
        *script_files(),
        ROSTERS,
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_data.py"),
        Path("scripts/chamber_data.py"),
        Path("experiments/chamber/trajectory.py"),
        Path("experiments/chamber/listening.py"),
        Path("experiments/sections/detect.py"),
        Path("experiments/revision/candidates.py"),
        Path("experiments/revision/detection.py"),
    ]
    for key, wav in data.items():
        inputs.extend(
            [
                wav,
                listen.bank.path(listen.bank.key(wav)),
                *(listen.views.path(v, key) for v in PASSES),
            ]
        )
    folder = dest / "features"
    jobs = [(wav, k, roster[k], folder, arm) for arm in CONTROLS for k, wav in data.items()]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[folder / k / (arm + ".json") for _, k, _, _, arm in jobs],
        output_dirs=[folder],
        settings={"workers": workers, "keys": sorted(data), "arms": list(CONTROLS)},
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(compute, jobs)):
            if (i + 1) % 10 == 0:
                print(i + 1, round(time.monotonic() - start, 1), flush=True)
    seal = trial.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Raw seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.dest, args.workers)
