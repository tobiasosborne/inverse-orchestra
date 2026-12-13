"""Estimate a dominant singing line in one or several unlabelled recordings."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import FPS, RATE
from experiments.singing.read import Reader, runs, voiced

from .duet_data import dump
from .singing_round import DECISION, sources

CUTS = DECISION / "calibration.json"
CALIBRATION = "f737b6e4d0545e865bea6d0045d6f802b4a31917e8930c1d15e7fdd6a81810e0"


def analyze(x, reader, cuts):
    decisions = reader.track(x)
    detected = {k: voiced(v, cuts[k]["cut"]) for k, v in decisions.items()}
    active = runs(decisions["ensemble"], cuts["ensemble"]["cut"])
    summary = {
        k: {
            "seconds": len(y) / FPS,
            "voiced_seconds": float(np.sum(y > 0)) / FPS,
            "fraction": float(np.mean(y > 0)),
            "median_pitch": float(np.median(y[y > 0])) if np.any(y > 0) else None,
        }
        for k, y in detected.items()
    }
    return decisions, {"summary": summary, "segments": active}


def run(paths, dest, device):
    verify_run(Path.cwd(), DECISION, CALIBRATION)
    profile = json.loads(CUTS.read_text())
    models = [(Path(k), v) for k, v in sorted(profile["models"].items())]
    paths = {file_sha256(p): p for p in paths}
    record = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *sources(),
            Path(__file__),
            "scripts/singing_round.py",
            CUTS,
            *(f for f, _ in models),
            *paths.values(),
        ],
        outputs=[dest / h / name for h in paths for name in ("tracks.npz", "regions.json")],
        settings={
            "calibration": CALIBRATION,
            "device": device,
            "audio": sorted(paths),
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    torch.set_num_threads(3)
    reader = Reader(models, device)
    for h in sorted(paths):
        wave, sr = sf.read(paths[h], always_2d=True, dtype="float32")
        x = wave[:, :2].mean(1)
        if sr != RATE:
            x = soxr.resample(x, sr, RATE)
        answer, report = analyze(x, reader, profile["methods"])
        dump(dest / h / "regions.json", report)
        with (dest / h / "tracks.npz").open("xb") as f:
            np.savez_compressed(f, **answer)
        print(
            h[:10],
            {k: round(r["fraction"], 4) for k, r in report["summary"].items()},
            round(time.monotonic() - start, 1),
            flush=True,
        )
    seal = record.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Recording seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    run(args.audio, args.out, args.device)
