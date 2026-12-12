"""Save predicted distributions from MusicNet's nominal score controls, before obtaining audio."""

import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.phrase.performance import DRAWS, level_curves, render

from .bow_play import OUT as BOW
from .bow_play import renderer
from .phrase_data import AUDIO, HORIZON, IDS, LABELS, OUT, SR, events, sha, write
from .phrase_fit import FILE
from .transition_fit import BANK, load
from .transition_predict import trace_from_notes

ROUND = OUT / "bach"


def settings():
    inputs = [
        BOW / "envelope.pt",
        BOW / "motions.npz",
        BANK,
        FILE,
        Path("benchmarks/phrase.md"),
        *Path("experiments/bow").glob("*.py"),
        *[
            Path(k)
            for k in (
                "scripts/phrase_data.py",
                "scripts/phrase_predict.py",
                "scripts/phrase_fit.py",
                "scripts/bow_play.py",
                "scripts/transition_predict.py",
                "scripts/transition_fit.py",
                "experiments/phrase/dynamics.py",
                "experiments/phrase/performance.py",
            )
        ],
    ]
    return {
        "code_and_models": {str(p): sha(p) for p in inputs},
        "labels": {k: sha(LABELS / (k + ".csv")) for k in IDS},
        "draws": DRAWS,
    }


def predict(key):
    torch.set_num_threads(1)
    score = events(key)
    trace = trace_from_notes(score)
    count = round(SR * (max(HORIZON, max(n["start"] + n["hold"] for n in trace)) + 0.35))
    with np.load(FILE) as f:
        model = dict(f)
    index, tracks = render(renderer(), score, trace, count, load(), model, limit=HORIZON)
    points = np.rint(score[index, 0] * SR).astype(int)
    return index, {
        k: np.array([level_curves(t, points) for t in values]) for k, values in tracks.items()
    }


def run():
    if ROUND.exists() or AUDIO.exists():
        raise FileExistsError("Preserve earlier predictions")
    start = time.monotonic()
    config = settings()
    write(ROUND / "freeze.json", config)
    files = {}
    with ProcessPoolExecutor(4) as pool:
        for key, (index, pred) in zip(IDS, pool.map(predict, IDS), strict=True):
            f = ROUND / (key + ".npz")
            np.savez_compressed(f, index=index, **pred)
            files[key] = sha(f)
            print(key, len(index), round(time.monotonic() - start, 1), flush=True)
    if settings() != config:
        raise ValueError("Changed inputs")
    path = ROUND / "seal.json"
    write(
        path,
        {
            "frozen": sha(ROUND / "freeze.json"),
            "files": files,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "seconds": time.monotonic() - start,
        },
    )
    print("Predictions", sha(path))


def verify():
    f = ROUND / "freeze.json"
    seal = json.loads((ROUND / "seal.json").read_text())
    if settings() != json.loads(f.read_text()) or seal["frozen"] != sha(f):
        raise ValueError("Changed model or source")
    if seal["files"] != {k: sha(ROUND / (k + ".npz")) for k in IDS}:
        raise ValueError("Changed performance")


if __name__ == "__main__":
    run()
