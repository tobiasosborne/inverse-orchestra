"""Fit contextual note suggestions on disjoint pitch and spelling tables."""

import argparse
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.orthography import FORMAT
from experiments.orthography.decode import infer
from experiments.orthography.spelling import POSITION, STEP, design, probabilities
from experiments.provenance import begin_run, file_sha256, verify_run

from .duet_data import dump
from .orthography_fit import inputs
from .orthography_inputs import material, simulate


def example(job):
    source, answers, weights = job
    meter, notes = material(source)
    mode = "disturbed" if int(source.stem[:8], 16) % 3 == 0 else "clean"
    data, trace = simulate(meter, notes, mode)
    keys, modes = infer(data, weights)
    pc, context, base = design(data, keys, modes)
    valid = np.flatnonzero((trace >= 0) & (notes[trace, 2] == data.notes[:, 2]))
    if len(valid) > 350:
        valid = valid[np.linspace(0, len(valid) - 1, 350).astype(int)]
    with np.load(answers, allow_pickle=False) as ref:
        truth = ref["step"][trace[valid]]
    return pc[valid], context[valid].astype("f"), base[valid].astype("f"), truth


def fit(rows, penalty=12.0):
    pc, x, base, truth = (np.concatenate(v) for v in zip(*rows, strict=True))
    x = x.astype(float)
    base = base.astype(float)
    expected = STEP[pc] == truth[:, None]
    if not np.all(expected.sum(axis=1) == 1):
        raise ValueError("Unrepresentable enharmonic label")
    q = POSITION[pc] / 12

    def objective(w):
        p = probabilities(pc, x, base, w)
        loss = -np.log(p[expected]).sum() + 0.5 * penalty * (w @ w)
        residual = p - expected
        grad = np.r_[np.einsum("nik,ni->k", base, residual), ((q * residual).sum(1)) @ x]
        return loss, grad + penalty * w

    result = minimize(
        objective,
        np.zeros(x.shape[1] + base.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 240},
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x


def run(root, seal, profile, profile_seal, dest, workers):
    import json

    jobs = inputs(root, seal)
    verify_run(Path.cwd(), profile, profile_seal)
    weights = np.array(json.loads((profile / "model.json").read_text())["profile"])
    files = [
        root / "seal.json",
        root / "panel.json",
        Path(__file__),
        Path("scripts/orthography_fit.py"),
        Path("scripts/orthography_inputs.py"),
        Path("symphony/engraving/pitch.py"),
        Path("symphony/quantize.py"),
        Path("orchestra/notation.py"),
        profile / "model.json",
        profile / "seal.json",
        *Path("experiments/orthography").glob("*.py"),
        *(f for job in jobs for f in job),
    ]
    out = dest / "model.json"
    lock = begin_run(
        Path.cwd(),
        dest,
        inputs=files,
        outputs=[out, dest / "resource.json"],
        settings={
            "workers": workers,
            "panel": seal,
            "profile": profile_seal,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        items = list(pool.map(example, [(*job, weights) for job in jobs], chunksize=8))
    spell = fit(items)
    dump(out, {"format": FORMAT, "profile": weights.tolist(), "spelling": spell.tolist()})
    dump(
        dest / "resource.json",
        {
            "seconds": time.monotonic() - start,
            "rows": sum(len(r[0]) for r in items),
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )
    digest = lock.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Checkpoint", file_sha256(out), "seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("profile", type=Path)
    p.add_argument("profile_seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    run(args.root, args.seal, args.profile, args.profile_seal, args.out, args.workers)
