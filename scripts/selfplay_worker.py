"""One fixed-name input, one cached observation set, one fresh process."""

import sys
from pathlib import Path

import numpy as np
import torch

from experiments.provenance import file_sha256
from experiments.sections import trained
from experiments.sections.views import Views
from experiments.selfplay.front import JOINT, initialize, observe
from experiments.selfplay.listener import Calibrator


def main(device):
    path = Path("take.wav")
    if list(Path(".").rglob("*.wav")) != [path]:
        raise ValueError("The listener expects just one anonymous waveform")
    model = Path("listener.npz")
    # The outer process checks the published digest before copying the file.
    listener = Calibrator(model, file_sha256(model))
    net = initialize(device)
    evidence, env, drums = observe(path, net, trained.load(JOINT), Views(directory=Path("cache")))
    result = listener.listen(path, evidence, env, drums)
    if not np.array_equal(result["replace"][:, :3], result["single"][:, :3]):
        raise ValueError("A fixed-inventory control changed the acoustic reading")
    for notes in result.values():
        if (
            notes.ndim != 2
            or notes.shape[1] != 6
            or not np.isfinite(notes).all()
            or np.any(notes[:, 1] <= notes[:, 0])
        ):
            raise ValueError("Invalid event output")
    with Path("result.npz").open("xb") as f:
        np.savez_compressed(f, **result)
    print("Maximum GPU reservation", torch.cuda.max_memory_reserved() if device == "cuda" else 0)


if __name__ == "__main__":
    main(sys.argv[1])
