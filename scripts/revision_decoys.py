"""Check presence decisions when the correct neighbouring note is still sounding."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.revision.challenge import design, stimulus, summarize
from experiments.revision.tone import RATE

from .duet_data import dump
from .revision_paired import DEV, KINDS, SEED, events, files, script_files


def coherence(record):
    """Fraction of local mixture energy explained by signed projection."""
    if abs(record["support"]) < 1e-10:
        return 0.0
    energy = -record["power"] / record["support"]
    return (energy - record["wave"]) ** 2 / (4 * max(energy, 1e-14))


def predict(job):
    source, output, i, kind = job
    with np.load(source) as raw:
        y = raw[kind]
        notes = events(raw["notes"])
    probes = design(notes, len(y) / RATE, SEED + i)
    removed = {p.index for p in probes}
    context = tuple(n for j, n in enumerate(notes) if j not in removed)
    signal, players, start = stimulus(y, notes, "joint")
    scene, _ = summarize(signal, context, players, start)
    records = []
    for p in probes:
        genuine = notes[p.index]
        live = scene.offer(genuine, players[genuine.chair])
        live.rendered.add(scene, 1)
        options = [scene.offer(n, players[n.chair]).record() for n in p.notes]
        live.rendered.add(scene, -1)
        records.append({"missing": live.record(), "intact": options})
    dump(output / f"{i:04}-{kind}.json", records)


def accepted(rows):
    loose = np.array([-r["cost"] >= 0.048 for r in rows])
    coherent = np.array([coherence(r) >= 0.006 for r in rows])
    signed = np.array([r["wave"] < 0 for r in rows])
    return {
        "count": len(rows),
        "loose": loose.mean(),
        "coherence": (loose & coherent).mean(),
        "strict": (loose & signed).mean(),
    }


def run(dest, workers):
    paths = files()
    jobs = [
        (path, dest / "predictions", i, kind)
        for i, path in enumerate(paths)
        for kind in KINDS
        if i not in DEV
    ]
    inputs = [
        *script_files(),
        Path("scripts/revision_decoys.py"),
        *[p for j, p in enumerate(paths) if j not in DEV],
    ]
    expected = [folder / f"{j:04}-{kind}.json" for _, folder, j, kind in jobs]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=expected,
        output_dirs=[dest / "predictions"],
        settings={"workers": workers, "cost": 0.048, "coherence": 0.006, "seed": SEED},
    )
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(predict, jobs))
    seal = trial.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Predictions", seal, flush=True)
    report = {}
    for signal in KINDS:
        grouped = {k: [] for k in ("missing", "near", "octave")}
        for source, path, i, kind in jobs:
            if kind != signal:
                continue
            with np.load(source) as raw:
                probes = design(events(raw["notes"]), len(raw[kind]) / RATE, SEED + i)
            records = json.loads((path / f"{i:04}-{kind}.json").read_text())
            for p, r in zip(probes, records, strict=True):
                grouped["missing"].append(r["missing"])
                for key in ("near", "octave"):
                    if key in p.roles:
                        grouped[key].append(r["intact"][p.roles.index(key)])
        report[signal] = {k: accepted(v) for k, v in grouped.items()}
        print(signal, report[signal])
    dump(dest / "report.json", {"seal": seal, "scores": report})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("outputs/revision/decoys"))
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.dest, args.workers)
