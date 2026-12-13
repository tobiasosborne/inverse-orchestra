"""Train role classifiers on 01–10. Export data-only inference arrays."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesClassifier

from experiments.foundation import observe
from experiments.foundation.candidates import LOW
from experiments.foundation.model import Forest, matrix
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import VIEWS, Views
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.parts import PARTS
from symphony.score import Attack, Chair

from .duet_data import dump
from .polyphony_priors import panel

VARIANTS = ("full", "detector", "direct", "standalone")


def label(rows, ref):
    """Distinct notes vote once each, including unisons across sections."""
    t, _, pitch = rows.meta.T
    tags = np.zeros((len(t), 2), bool)
    for k, part in enumerate(LOW):
        truth = ref[ref[:, 3] == part]
        for p in np.unique(truth[:, 2]):
            onset = truth[truth[:, 2] == p, 0]
            idx = np.flatnonzero(pitch == p)
            dt = abs(onset[:, None] - t[idx])
            # Within tolerance, use the same time and strength tradeoff
            # for detected notes and their weaker alternatives.
            loss = (dt / 0.1) ** 2 + 0.5 * (1 - rows.direct[idx, 5])
            i, j = linear_sum_assignment(np.where(dt <= 0.10000001, loss, 1e6))
            tags[idx[j[dt[i, j] <= 0.10000001]], k] = True
    return tags


def sample(job):
    wav, dest = job
    h = file_sha256(wav)
    bank = Views()
    views = [bank.load(view, h) for view in VIEWS]
    data = json.loads((dest / (h + ".json")).read_text())
    attacks = tuple(Attack(**(item | {"chair": Chair(**item["chair"])})) for item in data)
    ref = reference(wav)[0]
    examples = {}
    for variants, inputs in ((VARIANTS[:3], views), (("standalone",), ())):
        obs = observe(wav, attacks, inputs)
        y = label(obs.rows, ref)
        for arm in variants:
            x = matrix(obs.rows, obs.wave, arm)
            if arm == "direct":
                use = abs(obs.rows.direct[:, 2]) <= 1
                examples[arm] = x[use], y[use]
            else:
                examples[arm] = x, y
    return examples, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def pack(forest):
    """Concatenate trees using self-looping terminals."""
    roots = []
    arrays = []
    offset = 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        roots.append(offset)
        children = np.column_stack([tree.children_left, tree.children_right])
        links = np.where(children < 0, np.arange(len(children))[:, None], children) + offset
        arrays.append(
            (
                links.astype(np.int32),
                tree.feature.clip(min=0).astype(np.int32),
                tree.threshold,
                tree.value[:, 0, 1],
            )
        )
        offset += tree.node_count
    return Forest(
        np.array(roots, dtype=np.int32), *(np.concatenate(v) for v in zip(*arrays, strict=True))
    )


def train(job):
    variant, k, x, y = job
    part = PARTS[LOW[k]]
    ok = (x[:, 0] >= part.low) & (x[:, 0] <= part.high)
    clf = ExtraTreesClassifier(
        n_estimators=64, max_depth=17, min_samples_leaf=4, n_jobs=1, random_state=127
    )
    clf.fit(x[ok], y[ok, k])
    fitted = pack(clf)
    if not np.allclose(fitted.predict(x), clf.predict_proba(x)[:, 1], atol=1e-8, rtol=0):
        raise ValueError("Forest export changed predictions")
    return variant, k, fitted, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def fit(source, seal, out, workers):
    start = time.monotonic()
    files = verify_run(Path.cwd(), source, seal)
    inputs = [
        *files,
        source / "seal.json",
        Path(__file__),
        Path("scripts/polyphony_priors.py"),
        Path("scripts/duet_data.py"),
        Path("orchestra/corpus.py"),
        Path("orchestra/parts.py"),
        Path("symphony/score.py"),
        Path("experiments/sections/views.py"),
        *Path("experiments/foundation").glob("*.py"),
    ]
    paths = panel("train")
    bank = Views()
    for wav in paths:
        h = file_sha256(wav)
        inputs.extend((wav, ANNOTATIONS / (wav.stem + ".csv"), *(bank.path(v, h) for v in VIEWS)))
    dest = out / "forest.npz"
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=[dest, out / "resource.json"],
        settings={
            "training": seal,
            "workers": workers,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    bundle = {"format": "foundation/1", "variants": VARIANTS}
    with ProcessPoolExecutor(workers) as pool:
        rows, peaks = zip(*pool.map(sample, [(wav, source) for wav in paths]), strict=True)
        peak = max(peaks)
        jobs = []
        for variant in VARIANTS:
            x, y = (np.concatenate(v) for v in zip(*(row[variant] for row in rows), strict=True))
            for k in (0, 1):
                jobs.append((variant, k, x, y))
        for variant, k, model, rss in pool.map(train, jobs):
            peak = max(peak, rss)
            bundle.update({f"{variant}.{k}.{name}": a for name, a in vars(model).items()})
    np.savez_compressed(dest, **bundle)
    dump(out / "resource.json", {"seconds": time.monotonic() - start, "peak_worker_kib": peak})
    digest = lock.seal()
    verify_run(Path.cwd(), out, digest)
    print("Model", file_sha256(dest), "fit seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    fit(args.source, args.seal, args.out, args.workers)
