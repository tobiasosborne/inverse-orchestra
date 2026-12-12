"""Train grouped, multi-view section estimators on the first ten Beethoven passages."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import sklearn

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.provenance.sections import load_verified_sections
from experiments.sections.fit import labels, train
from experiments.sections.pool import reduce_views
from experiments.sections.trained import FIT, INITIAL, MODEL, PROFILE, RECEIPT, RECORD, WEIGHTS
from experiments.sections.views import VIEWS, Views
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.evidence import features
from orchestra.train import fit, targets

from .duet_data import dump
from .sections_audio import bsed


@lru_cache(maxsize=1)
def banks():
    return Views()


def groups():
    # Keep all four versions of two adjacent passages out at a time.
    return [[f for f in bsed() if (int(f.name[5:7]) - 1) // 2 == fold] for fold in range(5)]


def compose(fold):
    bank = banks()
    others = []
    held = []
    for j, paths in enumerate(groups()):
        for wav in paths:
            key = bank.banks[VIEWS[0]].key(wav).audio_sha256
            ref, _ = reference(wav)
            if j == fold:
                held.append((key, ref))
            else:
                d = bank.load(VIEWS[0], key)
                others.append((features(d)[0], targets(d["meta"], ref)))
    if len(others) != 32 or len(held) != 8:
        raise ValueError("Expected 32 training, 8 held-out recordings")
    weights = fit(others)
    samples = []
    for key, ref in held:
        op = reduce_views([bank.load(view, key) for view in VIEWS], weights)
        samples.append((op.features, labels(op.meta, ref)))
    return samples


def training_files():
    files = [
        Path(s)
        for s in (
            "scripts/sections_fit.py",
            "scripts/sections_audio.py",
            "orchestra/corpus.py",
            "orchestra/train.py",
            "orchestra/evidence.py",
            "orchestra/parts.py",
            "experiments/provenance/cache.py",
            "experiments/provenance/__init__.py",
            "experiments/provenance/sections.py",
        )
    ]
    files.extend([WEIGHTS, RECORD, PROFILE / "refit.npz"])
    files.extend(
        Path("experiments/sections") / (name + ".py")
        for name in ("fit", "trained", "views", "pool", "context")
    )
    views = banks()
    for group in groups():
        for wav in group:
            key = views.banks[VIEWS[0]].key(wav).audio_sha256
            files.extend([wav, ANNOTATIONS / (wav.stem + ".csv")])
            files.extend(views.path(v, key) for v in VIEWS)
    return files


def main(record, workers):
    load_verified_sections(Path.cwd(), RECORD, record)
    lock = begin_run(
        Path.cwd(),
        FIT,
        inputs=training_files(),
        outputs=[MODEL, RECEIPT],
        settings={
            "section_record": record,
            "sklearn": sklearn.__version__,
            "folds": [[file_sha256(p) for p in members] for members in groups()],
        },
    )
    start = time.monotonic()
    with ProcessPoolExecutor(min(workers, 5)) as pool:
        samples = [row for block in pool.map(compose, range(5)) for row in block]
    learner = train(samples, workers)
    joblib.dump(learner, MODEL, compress=3)
    counts = np.concatenate([y for _, y in samples])
    report = {
        "format": "section-listener/1",
        "section_record": record,
        "classifier": file_sha256(MODEL),
        "freeze": lock.freeze_digest,
        "proposals": len(counts),
        "distinct": int((counts > 0).sum()),
        "doubled": int((counts >= 2).sum()),
    }
    dump(RECEIPT, report)
    seal = lock.seal()
    verify_run(Path.cwd(), FIT, seal)
    print(
        "Training",
        report["proposals"],
        "proposals",
        report["distinct"],
        "labels",
        report["doubled"],
        "doubled",
        round(time.monotonic() - start, 1),
        "s",
    )
    print("Prediction loader digest", file_sha256(RECEIPT))
    print("Fit seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--section-record", default=INITIAL)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 13))
    args = p.parse_args()
    main(args.section_record, args.workers)
