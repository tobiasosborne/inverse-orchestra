"""Acquire observations of the supplemental doubled teaching studies only."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.provenance import begin_run, verify_run
from experiments.sections import trained
from experiments.sections.views import Views
from experiments.selfplay.front import JOINT, initialize, observe, sources
from experiments.selfplay.studio import HOME
from scripts.selfplay_doubles import EXTRA

SEAL = "b49aa5456ed4b895185c6894397694512ba5f8b7c53afe48058904a4941abaeb"
OUTPUT = HOME / "front-double"


def run(out, device):
    verify_run(Path.cwd(), EXTRA, SEAL)
    waves = sorted((EXTRA / "audio").glob("*.wav"))
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[Path(__file__), *sources(), *waves],
        outputs=[out / (f.stem + ".npz") for f in waves],
        settings={"device": device, "joint": JOINT, "seed": 401},
    )
    net = initialize(device)
    models = trained.load(JOINT)
    cache = Views(directory=HOME / "cache")
    for i, wave in enumerate(waves):
        first, env, drums = observe(wave, net, models, cache)
        with (out / (wave.stem + ".npz")).open("xb") as f:
            np.savez_compressed(f, **vars(first), env=env, drums=drums)
        print(
            "Observed",
            i + 1,
            len(first.meta),
            round(torch.cuda.max_memory_reserved() / 1e6) if device == "cuda" else 0,
            flush=True,
        )
    seal = frozen.seal()
    verify_run(Path.cwd(), out, seal)
    print("Proposals", seal, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--out", type=Path, default=OUTPUT)
    a = p.parse_args()
    run(a.out, a.device)
