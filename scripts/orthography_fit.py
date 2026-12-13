"""Fit a transposition-equivariant likelihood of the relative major tonic."""

import argparse
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from experiments.orthography.evidence import distributions, features, logits
from experiments.provenance import begin_run, file_sha256, verify_run

from .duet_data import dump
from .orthography_inputs import checked, material, signed, simulate, subset


def examples(job):
    source, labels = job
    meter, notes = material(source)
    with np.load(labels, allow_pickle=False) as data:
        tonic = data["fifths"] * 7 % 12
    xs = []
    for condition in ("clean", "disturbed"):
        heard, _ = simulate(meter, notes, condition)
        profile, _ = distributions(heard)
        xs.append(features(profile).astype(np.float32))
    w = np.full(len(tonic), 1.0 / max(24, len(tonic)))
    return np.concatenate(xs), np.tile(tonic, 2), np.tile(w, 2)


def fit(samples, penalty=35.0):
    x, y, w = (np.concatenate(v) for v in zip(*samples, strict=True))
    w /= w.mean()
    dimensions = x.shape[1:]
    rows = np.arange(len(y))
    design = x.reshape(len(x), -1)

    def objective(raw):
        score = logits(x, raw.reshape(dimensions))
        norm = logsumexp(score, axis=1)
        cost = (norm - score[rows, y]) @ w + 0.5 * penalty * (raw @ raw)
        likelihood = np.exp(score - norm[:, None])
        likelihood[rows, y] -= 1
        g = design.T @ (likelihood * w[:, None])
        gradient = sum(np.roll(g[:, k].reshape(dimensions), -k, axis=1) for k in range(12))
        return cost, gradient.ravel() + penalty * raw

    result = minimize(
        objective,
        np.zeros(int(np.prod(dimensions))),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 200},
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x.reshape(dimensions)


def inputs(root, seal):
    manifest = signed(root, seal)
    rows = subset(root, seal, ["fit"])
    return [
        (
            checked(manifest, root / "inputs" / (r["key"] + ".npz")),
            checked(manifest, root / "answers" / (r["key"] + ".npz")),
        )
        for r in rows
    ]


def run(root, seal, out, workers):
    jobs = inputs(root, seal)
    files = [
        root / "seal.json",
        root / "panel.json",
        Path(__file__),
        Path("scripts/orthography_inputs.py"),
        Path("experiments/orthography/evidence.py"),
        *(f for job in jobs for f in job),
    ]
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=[out / "model.json", out / "resource.json"],
        settings={
            "workers": workers,
            "panel": seal,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        samples = list(pool.map(examples, jobs, chunksize=8))
    weights = fit(samples)
    dump(out / "model.json", {"format": "orthography/1", "profile": weights.tolist()})
    dump(
        out / "resource.json",
        {
            "seconds": time.monotonic() - start,
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )
    digest = lock.seal()
    verify_run(Path.cwd(), out, digest)
    print("Model", file_sha256(out / "model.json"), "fit seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    run(args.root, args.seal, args.out, args.workers)
