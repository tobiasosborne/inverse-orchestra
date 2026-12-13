"""Generate and freeze sound-only one-note versus two-note predictions."""

import argparse
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from experiments.provenance import begin_run, verify_run
from experiments.revision.reattack import observations

from .duet_data import dump
from .revision_data import panel
from .revision_raw import PASSES, ROOT, ROSTERS, Listening, load

RAW_SEAL = "c8ea42ad9015c59280c06fcd23b916f9cb20f92f389e804cd03c71d255fc899f"
DEST = Path("runs/revision/boundaries")


def one(job):
    wav, key, seats, folder = job
    start = time.monotonic()
    listener = Listening()
    pool, y = load(wav, key, seats, listener)
    views = [listener.views.load(v, key) for v in PASSES]
    events, detector, flux, detail = observations(y, pool, views)
    data = {
        "base": [asdict(n) for n in pool.primary],
        "cut": pool.cut,
        "proposals": [asdict(b) for b in events],
        "detector": detector.tolist(),
        "flux": flux.tolist(),
        "measured": {k: x.tolist() for k, x in detail.items()},
        "seconds": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    dump(folder / (key + ".json"), data)
    print(key[:9], len(events), round(data["seconds"], 1), flush=True)


def run(raw, seal, dest, workers):
    verify_run(Path.cwd(), raw, seal)
    spec = json.loads((raw / "freeze.json").read_text())
    inputs = [
        *map(Path, spec["inputs"]),
        raw / "seal.json",
        Path("experiments/revision/reattack.py"),
        Path(__file__).relative_to(Path.cwd()),
    ]
    roster = json.loads(ROSTERS.read_text())
    jobs = [(wav, key, roster[key], dest / "features") for key, wav in panel().items()]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "features" / (k + ".json") for _, k, _, _ in jobs],
        settings={"keys": sorted(roster), "workers": workers, "previous_features": seal},
    )
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Boundary seal", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--raw", type=Path, default=ROOT)
    parser.add_argument("--seal", default=RAW_SEAL)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.raw, args.seal, args.dest, args.workers)
