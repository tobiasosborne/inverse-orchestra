"""One anonymous waveform to the existing five-view evidence and original decisions."""

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments.provenance import file_sha256
from experiments.sections import trained
from experiments.sections.detect import Evidence, events, infer, original
from experiments.sections.views import VIEWS
from orchestra.parts import PERC

JOINT = "38c22fdf8232729b1d0ff833d05ba1975810351ad64086a28487ec2fde4ebb58"
MANIFEST = Path("scripts/models.sha256")
DIGEST = "815de5fd2e46d8e424f6b6f0d303f94eaca197c9a4a826b930b32677090ce286"


def sources():
    if file_sha256(MANIFEST) != DIGEST:
        raise ValueError("Different acoustic checkpoint manifest")
    return [
        Path(__file__),
        MANIFEST,
        *[Path(row.split(maxsplit=1)[1]) for row in MANIFEST.read_text().splitlines() if row],
        trained.RECORD,
        trained.PROFILE / "refit.npz",
        trained.WEIGHTS,
        trained.RECEIPT,
        trained.MODEL,
        *[Path("orchestra") / f"{s}.py" for s in ("listen", "evidence", "parts")],
        *Path("experiments/sections").glob("*.py"),
        *Path("experiments/provenance").glob("*.py"),
        Path("symphony/score.py"),
    ]


def initialize(device):
    from orchestra.listen import Listener

    if file_sha256(MANIFEST) != DIGEST:
        raise ValueError("Wrong detector")
    subprocess.run(["sha256sum", "-c", "--quiet", str(MANIFEST)], check=True)
    os.environ["DETTATO_WEIGHTS"] = str(Path("weights").resolve())
    random.seed(401)
    np.random.seed(401)
    torch.manual_seed(401)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.29)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return Listener(device)


def table(notes):
    return np.array(
        [[a.start, a.end, a.pitch, a.part, a.source, a.affinity] for a in notes], float
    ).reshape(-1, 6)


def fixed(evidence, env, drums):
    rows = table(events(evidence, env, additional=True))
    return np.vstack([rows, drums])


def observe(path, net, models, cache):
    key = cache.observe(path, net)
    blocks = [cache.load(v, key) for v in VIEWS]
    first = infer(blocks, *models)
    env = blocks[0]["env"]
    drums = table([a for a in original(blocks[0], models[0]) if a.part == PERC])
    return first, env, drums


def recover(path):
    with np.load(path, allow_pickle=False) as data:
        return (
            Evidence(**{k: data[k] for k in Evidence.__dataclass_fields__}),
            data["env"],
            data["drums"],
        )
