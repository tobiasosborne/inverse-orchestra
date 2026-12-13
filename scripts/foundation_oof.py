"""Generate realistic low-string training inputs with one BSED pair withheld."""

import argparse
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.detect import events, infer
from experiments.sections.fit import labels, train
from experiments.sections.pool import reduce_views
from experiments.sections.views import VIEWS, Views
from orchestra.corpus import ANNOTATIONS, reference

from .duet_data import dump
from .polyphony_priors import PRIORS, panel

PRIORS_SEAL = "a8062aff8dd8560f636f6dcf52e0a0a7de245497af98ef5d2e05ea85d65bbda2"


def fold(job):
    index, dest = job
    start = time.monotonic()
    views = Views()
    weights = dict(np.load(PRIORS / f"fold-{index}.npz"))
    rows = []
    held = []
    for i, wav in enumerate(panel("train")):
        key = file_sha256(wav)
        blocks = [views.load(view, key) for view in VIEWS]
        if i // 8 == index:
            held.append((key, blocks))
            continue
        proposals = reduce_views(blocks, weights)
        target = labels(proposals.meta, reference(wav)[0])
        rows.append((proposals.features, target))
    estimators = train(rows, workers=1)
    for key, blocks in held:
        proposals = infer(blocks, weights, estimators)
        chosen = events(proposals, blocks[0]["env"], additional=True)
        dump(dest / (key + ".json"), [asdict(a) for a in chosen])
    return time.monotonic() - start, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(dest, workers):
    prior = verify_run(Path.cwd(), PRIORS, PRIORS_SEAL)
    sources = [
        *prior,
        PRIORS / "seal.json",
        Path(__file__),
        Path("scripts/polyphony_priors.py"),
        *Path("experiments/sections").glob("*.py"),
        Path("orchestra/corpus.py"),
        Path("orchestra/evidence.py"),
        Path("orchestra/parts.py"),
        Path("symphony/score.py"),
        Path("scripts/duet_data.py"),
    ]
    outputs = []
    views = Views()
    for path in panel("train"):
        key = file_sha256(path)
        sources.extend(
            [path, ANNOTATIONS / (path.stem + ".csv"), *(views.path(v, key) for v in VIEWS)]
        )
        outputs.append(dest / (key + ".json"))
    lock = begin_run(
        Path.cwd(),
        dest,
        inputs=sources,
        outputs=[*outputs, dest / "resource.json"],
        settings={"workers": workers, "priors": PRIORS_SEAL},
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        stats = list(pool.map(fold, [(i, dest) for i in range(5)]))
    dump(dest / "resource.json", {"seconds": time.monotonic() - start, "seconds_and_kib": stats})
    digest = lock.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Training input seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    run(args.out, args.workers)
