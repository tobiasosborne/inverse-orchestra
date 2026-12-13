"""Extract and pin teaching proposals. This command has no evaluation mode."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from experiments.provenance import begin_run, verify_run
from experiments.sections import trained
from experiments.sections.views import Views
from experiments.selfplay.front import JOINT, initialize, observe, sources
from experiments.selfplay.studio import HOME, LEARN

SEAL = "8e04e2ff533f259e9971437752e05a7193c058faa8f46d032fffce9a1b08819a"
OUTPUT = HOME / "front"


def run(out, device):
    verify_run(Path.cwd(), LEARN, SEAL)
    waves = sorted((LEARN / "audio").glob("*.wav"))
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
    start = time.monotonic()
    for i, wave in enumerate(waves):
        first, env, drums = observe(wave, net, models, cache)
        with (out / (wave.stem + ".npz")).open("xb") as f:
            np.savez_compressed(f, **vars(first), env=env, drums=drums)
        print(
            "Observed",
            i + 1,
            len(first.meta),
            round(time.monotonic() - start, 1),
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
