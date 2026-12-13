"""Learn recording-internal section corrections on BSED 01–10 out-of-fold estimates."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.part_motion.fit import fit
from experiments.part_motion.links import Track
from experiments.provenance import _write_record, begin_run, file_sha256, verify_run
from experiments.provenance.history import verify_history
from experiments.sections.detect import Evidence
from orchestra.corpus import ANNOTATIONS, reference

from .part_motion_predict import FIT, info, sources
from .sections_audio import bsed

OOF = Path("runs/corroboration/oof")
SEAL = "3ec44c663ad65a32b8c854fd2ad389d73955cde75657ecb02a031819e7f91641"
REVISION = "66a426eb811f858efcff5d160c88f4ba22542877"


def run(out):
    files = verify_history(Path.cwd(), OOF, SEAL, revision=REVISION)
    waves = bsed()[:40]
    keys = [file_sha256(p) for p in waves]
    folds = OOF / "folds.json"
    observed = [OOF / (k + ".npz") for k in keys]
    if (
        len(set(keys)) != 40
        or any(str(p) not in files for p in [folds, *observed])
        or json.loads(folds.read_bytes()) != {k: i // 8 for i, k in enumerate(keys)}
    ):
        raise ValueError("Inconsistent out-of-fold inputs")
    path = out / "model.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *sources(),
            Path(__file__),
            "scripts/sections_audio.py",
            "experiments/part_motion/fit.py",
            "experiments/provenance/history.py",
            "orchestra/corpus.py",
            OOF / "seal.json",
            OOF / "freeze.json",
            folds,
            *observed,
            *waves,
            *(ANNOTATIONS / (p.stem + ".csv") for p in waves),
        ],
        outputs=[path],
        settings=info(oof=SEAL, excerpts="01-10"),
    )

    def rows():
        for p, wav in zip(observed, waves, strict=True):
            with np.load(p, allow_pickle=False) as d:
                local = Evidence(**d)
            yield Track(local.meta[:, :3], local.support, local.scores("joint")), reference(wav)[0]

    model = fit(rows())
    print("Fitted", model["samples"], "rows with", model["positives"], "positives")
    print("Model SHA-256", _write_record(path, model))
    digest = frozen.seal()
    verify_run(Path.cwd(), out, digest)
    print("Fit seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FIT)
    run(p.parse_args().out)
