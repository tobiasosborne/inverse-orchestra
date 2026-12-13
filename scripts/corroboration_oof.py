"""Section probabilities for a second-stage test of independent performances.

Every statistic passed downstream for a query in BSED 01–10 is made with
both its excerpt and a neighbouring excerpt withheld at all learned stages.
Keep all four renditions of an excerpt together throughout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.detect import infer
from experiments.sections.fit import labels, train
from experiments.sections.pool import reduce_views
from experiments.sections.views import PRIMARY, VIEWS, Views
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.evidence import features
from orchestra.train import fit, targets

from .duet_data import dump
from .sections_audio import bsed


def panel():
    return bsed()[:40]


def weight_path(folder, omit):
    return folder / ("omit-" + "-".join(map(str, sorted(omit))) + ".npz")


def priors(job):
    omit, folder = job
    views = Views()
    rows = []
    for i, wav in enumerate(panel()):
        if i // 8 in omit:
            continue
        d = views.load(PRIMARY, file_sha256(wav))
        rows.append((features(d)[0], targets(d["meta"], reference(wav)[0])))
    weights = fit(rows)
    with weight_path(folder, omit).open("xb") as f:
        np.savez_compressed(f, **weights)


def fold(job):
    outer, folder = job
    views = Views()
    cached = {}
    held = []
    rows = []
    for i, wav in enumerate(panel()):
        key = file_sha256(wav)
        inner = i // 8
        blocks = [views.load(view, key) for view in VIEWS]
        if inner == outer:
            held.append((key, blocks))
            continue
        if inner not in cached:
            with np.load(weight_path(folder, (outer, inner)), allow_pickle=False) as data:
                cached[inner] = dict(data)
        proposals = reduce_views(blocks, cached[inner])
        rows.append((proposals.features, labels(proposals.meta, reference(wav)[0])))
    if len(held) != 8 or len(rows) != 32:
        raise ValueError("Incomplete out-of-fold split")
    model = train(rows, workers=1)
    with np.load(weight_path(folder, (outer,)), allow_pickle=False) as data:
        weights = dict(data)
    for key, blocks in held:
        evidence = infer(blocks, weights, model)
        with (folder / (key + ".npz")).open("xb") as f:
            np.savez_compressed(f, **vars(evidence))


def run(out, workers):
    import time
    from importlib.metadata import version

    views = Views()
    items = panel()
    folds = [(i,) for i in range(5)] + list(combinations(range(5), 2))
    files = [
        Path(__file__),
        "scripts/sections_audio.py",
        "scripts/duet_data.py",
        *Path("experiments/sections").glob("*.py"),
        *Path("experiments/provenance").glob("*.py"),
        "orchestra/train.py",
        "orchestra/corpus.py",
        "orchestra/parts.py",
        "orchestra/evidence.py",
        "symphony/score.py",
    ]
    keys = [file_sha256(wav) for wav in items]
    if len(set(keys)) != 40:
        raise ValueError("Training panel is incomplete or repeated")
    for wav, key in zip(items, keys, strict=True):
        files.extend([wav, ANNOTATIONS / (wav.stem + ".csv"), *(views.path(v, key) for v in VIEWS)])
    manifest = out / "folds.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=[
            manifest,
            *(weight_path(out, omit) for omit in folds),
            *(out / (k + ".npz") for k in keys),
        ],
        settings={
            "stage": "training",
            "outer_folds": 5,
            "workers": workers,
            "versions": {k: version(k) for k in ("torch", "numpy", "scipy", "scikit-learn")},
        },
    )
    t = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(priors, [(omit, out) for omit in folds]))
        print("Nested priors", time.monotonic() - t, flush=True)
        list(pool.map(fold, [(i, out) for i in range(5)]))
    dump(manifest, {key: i // 8 for i, key in enumerate(keys)})
    digest = frozen.seal()
    verify_run(Path.cwd(), out, digest)
    print("Elapsed seconds", time.monotonic() - t)
    print("Training evidence seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=5)
    args = p.parse_args()
    run(args.out, args.workers)
