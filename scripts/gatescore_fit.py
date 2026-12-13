"""Fit tiny note-value rankers on complete held-work splits and an OpenScore prior."""

import argparse
import json
import resource
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.gatescore import FORMAT
from experiments.gatescore.values import acoustic, options
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import PPQ, Score

from .chamber_data import DEVELOPMENT, GRADING, panels, reference_files
from .chamber_reference import load_reference
from .duet_data import dump
from .gatescore_observe import entries


def targets(score, midi):
    """Match only unique, exactly positioned pitch and section pairs for fitting."""
    source = defaultdict(list)
    for m in midi.notes:
        source[m.pitch, m.chair.section, m.start * PPQ].append(m)
    proposed = [(a.pitch, a.part, n.start) for n, a in score.rows()]
    counts = Counter(proposed)
    y = np.zeros(len(proposed), int)
    for j, key in enumerate(proposed):
        if counts[key] == 1 and len(source[key]) == 1:
            m = source[key][0]
            if not m.release_ambiguous and m.duration and m.duration > 0:
                value = m.duration * PPQ
                if value.denominator == 1:
                    y[j] = int(value)
    return y


def table(score, y, curves=None):
    bank = options(score)
    features = bank.features.copy()
    if curves is not None:
        features.update(acoustic(bank, score, curves))
    match = bank.length == y[bank.index]
    keep = np.logical_or.reduceat(match, bank.first)[bank.index]
    first = np.diff(bank.index, prepend=-1) != 0
    return tuple(features), np.column_stack(list(features.values()))[keep], match[keep], first[keep]


def example(job):
    ledger, root, row, curves = job
    score = Score.load(ledger)
    if row is not None:
        ref = load_reference(row, root)
        target = targets(score, ref.midi)
        return table(score, target, np.load(curves, allow_pickle=False))
    notes = np.load(root, allow_pickle=False)
    duration = PPQ * (notes[:, 1] - notes[:, 0])
    # Synthetic event IDs connect only the training examples to their
    # source duration. Neither IDs nor source names enter the features.
    y = np.array([duration[a.source] for _, a in score.rows()])
    return table(score, np.where(abs(y - np.rint(y)) < 1e-6, np.rint(y), 0.0))


def fit(tables, *, wave=False, penalty=20.0):
    keys = tables[0][0]
    if any(t[0] != keys for t in tables):
        raise ValueError("Inconsistent training features")
    use = np.array([wave or not name.startswith("wave_") for name in keys])
    x, y, start = (np.concatenate([t[k] for t in tables]) for k in (1, 2, 3))
    x = np.ascontiguousarray(x[:, use], dtype=float)
    i = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    if not len(first) or not np.all(np.add.reduceat(y, first) == 1):
        raise ValueError("Expected one legal duration per training example")

    def objective(beta):
        score = x @ beta
        score -= np.maximum.reduceat(score, first)[i]
        mass = np.exp(score)
        total = np.add.reduceat(mass, first)
        p = mass / total[i]
        loss = (np.log(total) - score[y]).sum() + 0.5 * penalty * (beta @ beta)
        return loss, (p - y) @ x + penalty * beta

    result = minimize(
        objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 160}
    )
    if not result.success:
        raise ValueError(result.message)
    return dict(zip(np.asarray(keys)[use].tolist(), result.x, strict=True))


def blend(real, prior):
    return {k: 0.8 * v + 0.2 * prior.get(k, 0.0) for k, v in real.items()}


def folds(works):
    """Hold out every arrangement of the same composition together."""
    for k in sorted(set(works)):
        yield k, tuple(j for j, name in enumerate(works) if name != k)


def _init(samples, prior):
    global _tables, _prior
    _tables, _prior = samples, prior


def train(job):
    ids, dest = job
    rows = [_tables[j] for j in ids]
    contact = fit(rows)
    wave = fit(rows, wave=True)
    model = {
        "format": FORMAT,
        "contact": blend(contact, _prior),
        "wave": blend(wave, _prior),
        "real": contact,
        "real_wave": wave,
        "prior": _prior,
    }
    dump(dest, model)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(root, seal, synthetic, simulation_seal, out, workers):
    start = time.monotonic()
    files = verify_run(Path.cwd(), root, seal)
    verify_run(Path.cwd(), synthetic, simulation_seal)
    inputs = [
        *files,
        root / "seal.json",
        synthetic / "seal.json",
        synthetic / "split.json",
        Path(__file__),
        *Path("experiments/gatescore").glob("*.py"),
        Path("experiments/values/choices.py"),
        Path("symphony/score.py"),
        *(
            Path("scripts") / (stem + ".py")
            for stem in ("gatescore_observe", "chamber_reference", "chamber_data", "duet_data")
        ),
    ]
    sources = entries()
    keys, works, jobs = [], [], []
    for role, rows in panels().items():
        folder = DEVELOPMENT if role == "dev" else GRADING
        for row in rows:
            key = row["files"][0]["sha256"]
            keys.append(key)
            works.append(row["work"])
            ledger = sources[key][0]
            inputs.extend((ledger, *reference_files(row, folder)))
            jobs.append((ledger, folder, row, root / (key + ".npy")))
    examples = []
    for key, meta in json.loads((synthetic / "split.json").read_text()).items():
        if meta["split"] == "fit":
            folder = synthetic / "examples" / key
            for name in ("assigned", "collapsed"):
                path = folder / (name + ".json")
                truth = folder / "truth.npy"
                inputs.extend([path, truth])
                examples.append((path, truth, None, None))
    tasks = []
    mapping = {}
    for j, (name, indices) in enumerate(folds(works)):
        file = out / f"work-{j:02d}.json"
        tasks.append((indices, file))
        for key, group in zip(keys, works, strict=True):
            if group == name:
                mapping[key] = file.name
    tasks.append((tuple(range(len(works))), out / "model.json"))
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=[out / "assignment.json", out / "resources.json", *(dest for _, dest in tasks)],
        settings={
            "workers": workers,
            "features": seal,
            "synthetic": simulation_seal,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        samples = list(pool.map(example, jobs))
        simulated = list(pool.map(example, examples))
    prior = fit(simulated, penalty=25.0)
    simulation_size = sum(int(d[2].sum()) for d in simulated)
    del simulated
    dump(out / "assignment.json", mapping)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(samples, prior)) as pool:
        peak = max(pool.map(train, tasks))
    dump(
        out / "resources.json",
        {
            "seconds": time.monotonic() - start,
            "size": sum(int(d[2].sum()) for d in samples),
            "synthetic": simulation_size,
            "peak_fit_worker_kib": peak,
        },
    )
    digest = lock.seal()
    verify_run(Path.cwd(), out, digest)
    print("Checkpoint", file_sha256(out / "model.json"), "fit seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("seal")
    p.add_argument("examples", type=Path)
    p.add_argument("simulation_seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = p.parse_args()
    run(args.features, args.seal, args.examples, args.simulation_seal, args.out, args.workers)
