"""Search inside held notes using the frozen single-concert BSED attacks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.performances.warp import audio
from experiments.provenance import _atomic_file, _read_record, begin_run, file_sha256, verify_run
from experiments.renewal.read import ARMS, motions

from .part_motion_predict import EVIDENCE, PIN, info, panel
from .sections_audio import bsed

FIT = Path("runs/renewal/fit")
FORECAST = Path("outputs/renewal/first")
FORMAT = "inverse-orchestra/renewal-1"


def sources():
    return [
        Path(__file__),
        "benchmarks/renewal.md",
        "scripts/part_motion_predict.py",
        "scripts/sections_audio.py",
        "experiments/renewal/__init__.py",
        "experiments/renewal/observe.py",
        "experiments/renewal/read.py",
        "experiments/performances/warp.py",
        "experiments/provenance/__init__.py",
        "orchestra/parts.py",
    ]


def settings(**kw):
    d = info(**kw)
    d["versions"].update({k: version(k) for k in ("scikit-learn", "soundfile", "soxr")})
    return d


def issue(job):
    wav, table, model, digest, path = job
    raw = _read_record(model, digest)
    if raw["version"] != FORMAT:
        raise ValueError("Wrong stroke predictor")
    with np.load(table, allow_pickle=False) as data:
        rows = data["single"]
    outputs = motions(raw["models"], rows, audio(wav))
    if set(outputs) != set(ARMS):
        raise ValueError("Incomplete panel")
    with _atomic_file(path) as f:
        np.savez_compressed(f, **outputs)
    return len(outputs["full"]) - len(rows)


def run(fit, seal, out, workers):
    model = fit / "model.json"
    frozen = _read_record(fit / "seal.json", seal)
    digest = file_sha256(model)
    if frozen["outputs"] != {str(model): digest}:
        raise ValueError("Different stroke model")
    tables = panel()
    waves = bsed()[48:]
    keys = [file_sha256(w) for w in waves]
    if keys != [p.stem for p in tables]:
        raise ValueError("Unrecognized recordings")
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *sources(),
            *waves,
            *tables,
            EVIDENCE / "seal.json",
            EVIDENCE / "freeze.json",
            fit / "seal.json",
            model,
        ],
        outputs=[out / p.name for p in tables],
        settings=settings(
            primary="full", cutoff=0.45, keys=keys, evidence=PIN, fit=seal, arms=ARMS
        ),
    )
    jobs = [(w, p, model, digest, out / p.name) for w, p in zip(waves, tables, strict=True)]
    with ProcessPoolExecutor(workers) as pool:
        added = list(pool.map(issue, jobs))
    stamp = lock.seal()
    verify_run(Path.cwd(), out, stamp)
    print("New attacks", sum(added))
    print("Forecast seal", stamp)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_seal")
    p.add_argument("--out", type=Path, default=FORECAST)
    p.add_argument("--fit", type=Path, default=FIT)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    a = p.parse_args()
    run(a.fit, a.fit_seal, a.out, a.workers)
