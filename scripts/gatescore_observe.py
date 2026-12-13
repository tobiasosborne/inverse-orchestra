"""Read only archived original ledgers and their waveform inputs."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.gatescore.acoustic import measure
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import Score

from .duet_data import dump

ARCHIVES = {
    "development": (
        Path("outputs/chamber/crossfit"),
        "ec7a6c282758118c095e32253ebb9b1e69aab5c9b692543949dd7db0b2172c6b",
        10,
    ),
    "transfer": (
        Path("outputs/chamber/first"),
        "3dc5c9703cbfd0731542e4f6eb3c025109a3eed3fae86476c85c4ed030471a2a",
        24,
    ),
    "live": (
        Path("outputs/chamber-live/first"),
        "faad28d856b72f42d7c5b27d32cf26969ae5025ecbe54284bcb4f27242633ad7",
        9,
    ),
}


def entries(live=False):
    """Verify the declared subset rather than requiring historical source packages."""
    result = {}
    for name, (root, digest, n) in ARCHIVES.items():
        if (name == "live") != live:
            continue
        if file_sha256(root / "seal.json") != digest:
            raise ValueError("Changed original forecast")
        outputs = json.loads((root / "seal.json").read_text())["outputs"]
        suffix = "/ungrouped/original/ledger.json" if live else "/audio/ledger.json"
        files = [Path(s) for s in outputs if s.endswith(suffix)]
        if len(files) != n:
            raise ValueError("Incomplete panel")
        for ledger in sorted(files):
            key = ledger.relative_to(root / "predictions").parts[0]
            audio = (root / "inputs" / "audio" if live else Path("runs/chamber/audio")) / (
                key + ".wav"
            )
            if (
                file_sha256(ledger) != outputs[str(ledger)]
                or file_sha256(audio) != key
                or key in result
            ):
                raise ValueError("Altered or repeated input")
            result[key] = (ledger, audio)
    return result


def job(args):
    ledger, audio, dest = args
    score = Score.load(ledger)
    curves = measure(audio, score)
    np.save(dest, curves, allow_pickle=False)
    return len(curves), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(dest, live, workers):
    inputs = entries(live)
    jobs = [(ledger, audio, dest / (key + ".npy")) for key, (ledger, audio) in inputs.items()]
    files = [
        Path(__file__),
        Path("experiments/gatescore/acoustic.py"),
        Path("symphony/score.py"),
        *(v for paths in inputs.values() for v in paths),
    ]
    lock = begin_run(
        Path.cwd(),
        dest,
        inputs=files,
        outputs=[dest / "resources.json", *(j[2] for j in jobs)],
        settings={
            "live": live,
            "workers": workers,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        counts, rss = zip(*pool.map(job, jobs), strict=True)
    dump(
        dest / "resources.json",
        {"seconds": time.monotonic() - start, "peak_worker_kib": max(rss), "notes": sum(counts)},
    )
    digest = lock.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Waveform seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--live", action="store_true")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = p.parse_args()
    run(args.out, args.live, args.workers)
