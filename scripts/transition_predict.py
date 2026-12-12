"""Synthesize from note controls before accessing held-out dry signals."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.bow.analysis import RATE
from experiments.bow.transitions import measure, render

from .bow_phrase import OUT, ROOT
from .bow_play import renderer
from .duet_data import dump, sha
from .transition_fit import BANK, RESULT, ids, load, notes

ARMS = ("original", "common", "context")
TEST_AUDIO = ROOT / "transition-test"


def trace_from_notes(score):
    line = []
    for j, (a, b, p) in enumerate(score):
        delta = score[j + 1, 0] - a if j + 1 < len(score) else b - a + 0.2
        hold = max(0.055, min(b - a, delta) - min(0.035, 0.1 * max(0, delta)))
        line.append(
            {"part": 0, "start": float(a), "pitch": int(p), "velocity": 70.0, "hold": float(hold)}
        )
    return line


def predict(key):
    torch.set_num_threads(1)
    model = load()
    score = notes(key)
    line = trace_from_notes(score)
    count = round(RATE * (max(v["start"] + v["hold"] for v in line) + 0.35))
    sounds, report, _ = render(renderer(), score, line, count, model)
    targets = np.array([v[0] for v in report], int)
    values = {k: measure(sounds[k], score[targets, 0]) for k in ARMS}
    print(key, len(report), flush=True)
    return key, targets, values


def state(role):
    files = [
        BANK,
        OUT / "motions.npz",
        OUT / "envelope.pt",
        Path("benchmarks/transitions.md"),
        Path("scripts/transition_predict.py"),
        Path("scripts/transition_fit.py"),
        Path("scripts/bow_play.py"),
        Path("scripts/duet_reference.py"),
        *Path("experiments/bow").glob("*.py"),
    ]
    return {
        "role": role,
        "source": {str(p): sha(p) for p in sorted(files)},
        "score": {k: hashlib.sha256(notes(k).tobytes()).hexdigest() for k in ids(role)},
    }


def run(role):
    out = RESULT / role
    if role == "test":
        if out.exists() or TEST_AUDIO.exists():
            raise FileExistsError("Preserve first transition predictions")
        if subprocess.check_output(["git", "status", "--porcelain"]):
            raise RuntimeError("Commit or isolate changes first")
    out.mkdir(exist_ok=True, parents=True)
    settings = state(role)
    files = {}
    with ProcessPoolExecutor(4) as pool:
        for key, index, scores in pool.map(predict, ids(role)):
            f = out / (key + ".npz")
            np.savez_compressed(f, index=index, **scores)
            files[key] = sha(f)
    if settings != state(role):
        raise ValueError("Changed inputs")
    dump(
        out / "seal.json",
        {
            "settings": settings,
            "files": files,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    print("Seal", sha(out / "seal.json"))


def verify(role):
    folder = RESULT / role
    seal = json.loads((folder / "seal.json").read_text())
    if seal["settings"] != state(role) or seal["files"] != {
        k: sha(folder / (k + ".npz")) for k in ids(role)
    }:
        raise ValueError("Transition inputs or predictions changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("dev", "test"))
    run(parser.parse_args().role)
