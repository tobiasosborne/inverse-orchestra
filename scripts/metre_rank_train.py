"""Train 26 work-omission models on previously exposed chamber development data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.metre_rank import VERSION, adjust
from experiments.metre_rank.fit import Example, crossfit
from experiments.metre_rank.hypotheses import generate
from experiments.provenance import begin_run
from scripts.chamber_data import DEVELOPMENT, GRADING, panels, reference_files
from scripts.chamber_meter_study import _reference_anchors
from scripts.chamber_reference import load_reference
from scripts.metre_rank_data import ROOT, catalog, dump, inputs, listen


def labels(pool, reference):
    # Only training and calibration see ordered-pitch links and source meters.
    at, true = _reference_anchors(reference).T
    if not len(at) or not reference.midi.signatures:
        raise ValueError("Missing supervision")
    meter = reference.midi.signatures[0][1]
    positions, target, correct = {}, [], []
    for item in pool.proposals:
        key = id(item.pulse)
        if key not in positions:
            positions[key] = item.pulse.position(at)
        err = abs(positions[key] * item.rate + item.offset - true)
        fraction = np.mean(err < 0.125)
        quality = 0.5 * (fraction + np.exp(-0.5 * (err / 0.115) ** 2).mean())
        n, d = item.meter
        same_bar = n * meter[1] == d * meter[0]
        target.append((0.35 + 0.25 * same_bar + 0.4 * (item.meter == meter)) * quality)
        if item.meter == meter:
            clock = item.clock()
            adjusted, _ = adjust(clock, pool)
            fraction = np.mean(abs(adjusted.position(at) - true) < 0.125)
        correct.append(item.meter == meter and fraction >= 0.5)
    return np.array(target), np.array(correct)


def example(job):
    key, source, work, row, root = job
    d, attacks, seed = listen(key, source)
    pool = generate(d, attacks, seed)
    ref = load_reference(row, root, shift_controls=False)
    score, success = labels(pool, ref)
    return pool.features, Example(work, pool.x, score, success, pool.distinct())


def train(dest, workers):
    sources = catalog()
    table = [
        (r, DEVELOPMENT if split == "dev" else GRADING)
        for split, rows in panels().items()
        for r in rows
    ]
    works = {name: i for i, name in enumerate(sorted({r["work"] for r, _ in table}))}
    if len(works) != 26:
        raise ValueError("Expected 26 work groups")
    jobs = []
    raw = []
    for row, root in table:
        h = row["files"][0]["sha256"]
        jobs.append((h, sources[h], works[row["work"]], row, root))
        raw.extend(reference_files(row, root))
    out = [dest / f"omit-{i:02}.npz" for i in works.values()]
    out.extend([dest / "all.npz", dest / "assignments.json"])
    run = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *inputs(sources),
            *raw,
            Path(__file__),
            "benchmarks/urmp.json",
            "scripts/chamber_data.py",
            "scripts/chamber_meter_study.py",
            "scripts/chamber_reference.py",
        ],
        outputs=out,
        settings={"development": True, "works": 26, "inner": "omit two works"},
    )
    with ProcessPoolExecutor(workers) as executor:
        result = list(executor.map(example, jobs))
    names, examples = zip(*result)
    if len(set(names)) != 1:
        raise ValueError("Candidate descriptions differ")
    models = crossfit(names[0], examples)
    for work, m in models.items():
        path = dest / "all.npz" if work is None else out[work]
        with path.open("xb") as f:
            np.savez(
                f, format=VERSION, features=m.features, weights=m.weights, calibration=m.calibration
            )
    dump(dest / "assignments.json", {h: out[g].name for h, _, g, _, _ in jobs})
    print("Fitted", len(models) - 1, "omissions and one all-work model. Seal", run.seal())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "fit")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    args = p.parse_args()
    train(args.out, args.workers)
