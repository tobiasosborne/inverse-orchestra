"""Perturb anonymous attacks, holding detector logits and seed clocks fixed."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.metre_rank import Model, rank
from experiments.provenance import begin_run, verify_run
from scripts.metre_rank_data import OUT, ROOT, catalog, dump, inputs, listen
from scripts.metre_rank_predict import models


def disturb(attacks, repeat):
    labels = {}
    notes = np.array(
        [(a.start, a.end, a.pitch, labels.setdefault(a.chair, len(labels))) for a in attacks]
    )
    rng = np.random.default_rng([611, repeat])
    scale = rng.uniform(0.010, 0.022)
    notes[:, 0] = np.maximum(0, notes[:, 0] + rng.normal(0, scale, len(notes)))
    notes[:, 1] = np.maximum(notes[:, 0] + 0.03, notes[:, 1] + rng.normal(0, 0.034, len(notes)))
    return notes[rng.random(len(notes)) > 0.045]


def run(job):
    key, source, path, original = job
    d, attacks, seed = listen(key, source)
    model = Model.load(path)
    first = json.loads(original.read_bytes())["ranked"][0]["clock"]
    base = Clock.from_dict(first)
    times = np.array([a.start for a in attacks])
    before = base.position(times)
    results = []
    for repeat in range(6):
        rival = rank(d, disturb(attacks, repeat), seed=seed, model=model, limit=1)[0].clock
        support = float(np.mean(abs(rival.position(times) - before) < 0.125))
        same = rival.meters[0] == base.meters[0]
        results.append(
            {
                "clock": rival.as_dict(),
                "within": support,
                "same_meter": same,
                "agreement": same and support >= 0.5,
            }
        )
    return key, results


def check(dest, source, seal, fit, workers):
    verify_run(Path.cwd(), source, seal)
    fitseal = json.loads((source / "freeze.json").read_bytes())["settings"]["fit_seal"]
    index = models(fit, fitseal)
    data = catalog()
    jobs = [(h, data[h], p, source / "predictions" / h / "report.json") for h, p in index.items()]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *inputs(data),
            Path(__file__),
            "scripts/metre_rank_predict.py",
            *set(index.values()),
            source / "seal.json",
            fit / "seal.json",
            fit / "assignments.json",
            *(j[-1] for j in jobs),
        ],
        outputs=[dest / "stability.json"],
        settings={"predictions": seal, "replicates": 6},
    )
    with ProcessPoolExecutor(workers) as executor:
        reports = dict(executor.map(run, jobs))
    dump(dest / "stability.json", reports)
    same = np.array([[r["agreement"] for r in results] for results in reports.values()])
    print(
        "Agreement",
        same.sum(),
        "of",
        same.size,
        "stable across six",
        same.all(1).sum(),
        "seal",
        trial.seal(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--fit", type=Path, default=ROOT / "fit")
    p.add_argument("--predictions", type=Path, default=OUT / "final")
    p.add_argument("--out", type=Path, default=OUT / "stability")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    a = p.parse_args()
    check(a.out, a.predictions, a.seal, a.fit, a.workers)
