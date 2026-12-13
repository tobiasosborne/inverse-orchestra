"""Fit reattack scores using only BSED 01–10 acoustic tables and audio."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.performances.warp import audio
from experiments.provenance import _write_record, begin_run, file_sha256, verify_run
from experiments.provenance.history import verify_history
from experiments.renewal.learn import fit, labels, pack
from experiments.renewal.observe import WIDTHS, observe
from experiments.sections.detect import Evidence, events
from orchestra.corpus import ANNOTATIONS, reference

from .corroboration_predict import event_table
from .part_motion_fit import OOF, REVISION, SEAL
from .renewal_predict import FIT, FORMAT, settings, sources
from .sections_audio import bsed


def example(wav):
    with np.load(OOF / (file_sha256(wav) + ".npz"), allow_pickle=False) as raw:
        ev = Evidence(**raw)
    # The archived tables have no envelope. Velocity is absent from event_table.
    kept = event_table(events(ev, np.ones(1), additional=True))
    grid, x = observe(kept, audio(wav))
    return x, labels(grid, kept, reference(wav)[0])


def run(out, workers):
    known = verify_history(Path.cwd(), OOF, SEAL, revision=REVISION)
    waves = bsed()[:40]
    keys = [file_sha256(w) for w in waves]
    files = [OOF / (k + ".npz") for k in keys]
    folds = OOF / "folds.json"
    if (
        len(set(keys)) != 40
        or any(str(p) not in known for p in [folds, *files])
        or json.loads(folds.read_bytes()) != {k: i // 8 for i, k in enumerate(keys)}
    ):
        raise ValueError("Wrong out-of-fold panel")
    model = out / "model.json"
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *sources(),
            Path(__file__),
            "scripts/part_motion_fit.py",
            "scripts/corroboration_predict.py",
            "symphony/score.py",
            "experiments/provenance/history.py",
            "experiments/renewal/learn.py",
            "experiments/sections/detect.py",
            "orchestra/corpus.py",
            OOF / "seal.json",
            OOF / "freeze.json",
            folds,
            *files,
            *waves,
            *(ANNOTATIONS / (w.stem + ".csv") for w in waves),
        ],
        outputs=[model],
        settings=settings(oof=SEAL, seed=5241, excerpts="01-10"),
    )
    with ProcessPoolExecutor(workers) as pool:
        xx, yy = zip(*pool.map(example, waves), strict=True)
    x, y = np.concatenate(xx), np.concatenate(yy)
    print("Examples", x.shape, "positives", int(y.sum()), flush=True)
    models = fit(x, y)
    bundle = {name: pack(tree, x[:, : WIDTHS[name]]) for name, tree in models.items()}
    digest = _write_record(
        model,
        {
            "format": 1,
            "version": FORMAT,
            "models": bundle,
            "examples": len(y),
            "positives": int(y.sum()),
        },
    )
    print("Model SHA-256", digest)
    seal = lock.seal()
    verify_run(Path.cwd(), out, seal)
    print("Fit seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FIT)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    a = p.parse_args()
    run(a.out, a.workers)
