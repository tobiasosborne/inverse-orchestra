"""Seal and grade one-note decisions on paired chamber exercises."""

import argparse
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.revision.challenge import CONTROLS, compare, design
from experiments.revision.tone import RATE
from symphony.score import Attack, Chair

from .duet_data import dump

PAIR = Path("runs/portfolio/paired")
OUT = Path("outputs/revision/paired")
SEED = 39047
DEV = frozenset(int(x) for x in np.random.default_rng(SEED).permutation(96)[:32])
KINDS = ("recorded", "synthetic")


def files():
    return [PAIR / f"{k:04}.npz" for k in range(96)]


def script_files():
    return [
        Path("scripts/revision_paired.py"),
        Path("scripts/duet_data.py"),
        Path("symphony/score.py"),
        Path("orchestra/parts.py"),
        Path("experiments/provenance/__init__.py"),
        *(
            Path("experiments/revision") / (n + ".py")
            for n in ("__init__", "tone", "loss", "challenge")
        ),
    ]


def events(rows):
    return tuple(
        Attack(float(a), float(b), int(p), Chair(int(k), int(s) + 1), 80, 1.0, 1.0, i)
        for i, (a, b, p, k, s) in enumerate(rows)
    )


def predict(job):
    source, output, index, kind, arms = job
    time0 = time.monotonic()
    with np.load(source) as raw:
        y = raw[kind]
        notes = events(raw["notes"])
    probes = design(notes, len(y) / RATE, SEED + index)
    values = {arm: compare(y, notes, probes, arm) for arm in arms}
    dump(
        output / f"{index:04}-{kind}.json",
        {
            "scores": values,
            "probes": [p.index for p in probes],
            "elapsed_s": time.monotonic() - time0,
            "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


def run(dest, workers, arms):
    inputs = files()
    names = [dest / "predictions" / f"{i:04}-{k}.json" for i in range(len(inputs)) for k in KINDS]
    jobs = [
        (path, dest / "predictions", i, k, arms) for i, path in enumerate(inputs) for k in KINDS
    ]
    manifest = begin_run(
        Path.cwd(),
        dest,
        inputs=[*inputs, *script_files()],
        outputs=names,
        output_dirs=[dest / "predictions"],
        settings={
            "workers": workers,
            "arms": list(arms),
            "calibration": sorted(DEV),
            "seed": SEED,
            "fit_fraction": 0.35,
            "start_fraction": 0.5,
        },
    )
    timer = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(predict, jobs)):
            if (i + 1) % 12 == 0:
                print(i + 1, len(jobs), round(time.monotonic() - timer, 2), flush=True)
    seal = manifest.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Paired seal", seal, flush=True)
    return seal


def grade(dest, seal):
    verify_run(Path.cwd(), dest, seal)
    result = []
    for i, source in enumerate(files()):
        with np.load(source) as z:
            notes = events(z["notes"])
            probes = design(notes, len(z["recorded"]) / RATE, SEED + i)
        for kind in KINDS:
            record = json.loads((dest / "predictions" / f"{i:04}-{kind}.json").read_text())
            if record["probes"] != [p.index for p in probes]:
                raise ValueError("Challenge does not match the answer key")
            for arm, choices in record["scores"].items():
                for p, values in zip(probes, choices, strict=True):
                    costs = {r: v for r, v in zip(p.roles, values, strict=True)}
                    result.append((i, kind, arm, costs))
    arms = sorted({a for _, _, a, _ in result})
    # Calibrate the acceptance cost on positives and absent neighbours
    # using only one third of the exercise IDs, both renderings together.
    report = {"seal": seal, "records": len(result), "thresholds": {}, "scores": {}}
    for arm in arms:

        def rows(dev, kind=None, arm=arm):
            return [
                r for i, k, a, r in result if (i in DEV) == dev and a == arm and kind in (None, k)
            ]

        def costs(group, name):
            return np.array([-r[name]["cost"] for r in group if name in r])

        learn = rows(True)
        pos = costs(learn, "positive")
        neg = np.r_[costs(learn, "near"), costs(learn, "octave")]
        threshold = max(
            np.linspace(0, 0.3, 151), key=lambda p: np.mean(pos >= p) - np.mean(neg >= p)
        )
        report["thresholds"][arm] = threshold
        report["scores"][arm] = {}
        for kind in KINDS:
            group = rows(False, kind)
            score = {"n": len(group), "accept": np.mean(costs(group, "positive") >= threshold)}
            for name in ("near", "octave", "section"):
                pool = [r for r in group if name in r]
                delta = costs(pool, "positive") - costs(pool, name)
                score[name] = {
                    "n": len(pool),
                    "correct": np.mean(delta > 0),
                    "ties": sum(delta == 0),
                    "mean_margin": delta.mean(),
                    "accept": np.mean(costs(pool, name) >= threshold),
                }
            report["scores"][arm][kind] = score
            print(
                arm,
                kind,
                len(group),
                round(float(threshold), 4),
                *[round(float(score[k]["correct"]), 4) for k in ("near", "octave", "section")],
                round(float(score["accept"]), 4),
                round(float(score["near"]["accept"]), 4),
            )
    dump(dest / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 7))
    args = parser.parse_args()
    grade(args.dest, run(args.dest, args.workers, tuple(CONTROLS)))
