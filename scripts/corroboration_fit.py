"""Fit recalibration and paired attacks on BSED 01–10 only."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.corroboration import features, fit
from experiments.corroboration.panel import inputs, partners, routes
from experiments.polyphony.match import labels
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.detect import Evidence
from orchestra.corpus import ANNOTATIONS, reference

from .sections_audio import bsed

OOF = Path("runs/corroboration/oof")
OOF_SEAL = "3ec44c663ad65a32b8c854fd2ad389d73955cde75657ecb02a031819e7f91641"


def run(out):
    files = verify_run(Path.cwd(), OOF, OOF_SEAL)
    paths = bsed()[:40]
    keys = [file_sha256(p) for p in paths]
    models = {n: out / f"model-{n}.json" for n in (1, 3)}
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *inputs(),
            Path(__file__),
            "scripts/corroboration_oof.py",
            "orchestra/corpus.py",
            "experiments/polyphony/match.py",
            *paths,
            *(ANNOTATIONS / (p.stem + ".csv") for p in paths),
            OOF / "seal.json",
            *files,
        ],
        outputs=models.values(),
        settings={"study": "calibrate 01-10", "oof": OOF_SEAL, "ridge": 6.0},
    )
    folds = json.loads((OOF / "folds.json").read_bytes())
    if folds != {k: i // 8 for i, k in enumerate(keys)}:
        raise ValueError("Inconsistent training split")
    tables = {}
    targets = {}
    for path, k in zip(paths, keys, strict=True):
        src = OOF / (k + ".npz")
        if str(src) not in files:
            raise ValueError("Missing out-of-fold evidence")
        with np.load(src, allow_pickle=False) as d:
            tables[k] = Evidence(**d)
        targets[k] = labels(tables[k].meta, reference(path)[0]) > 0
    matches = routes(keys)
    for n, name in models.items():

        def examples(count):
            for i, k in enumerate(keys):
                others = list(partners(keys, i, tables, matches))[:count]
                yield features(tables[k], k, others), targets[k]

        model = fit(examples(n))
        model.save(name)
        print(name, file_sha256(name), flush=True)
    seal = frozen.seal()
    verify_run(Path.cwd(), out, seal)
    print("Paired model seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
