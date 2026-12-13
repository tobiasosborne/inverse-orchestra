"""Check whether short analysis windows favor the signed test on the first halves."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.phase_fit import Source, fit
from experiments.phase_fit.events import DEFAULT, PITCHES
from experiments.provenance import begin_run, verify_run

from .duet_data import dump
from .phase_fit_measure import panel, sources

WIDE = replace(DEFAULT, hold=96)
WIDTHS = (24, 48, 96)
SEED = 6251
OUT = Path("outputs/phase-fit/horizon")


def centers(samples):
    """Two separate slots per 400 ms pair. Randomize timing without hearing audio."""
    slot = DEFAULT.rate // 5
    starts = np.arange(samples // (4 * slot)) * 2 * slot
    which = np.random.default_rng(SEED).integers(0, 2, size=len(starts))
    return np.column_stack([starts + slot // 2 + slot * k for k in (which, 1 - which)])


def nested(forecast, held, width):
    """Use a central subinterval. Both training flanks must remain identical."""
    delta = forecast.plan.hold - width
    if delta < 0 or delta % 2:
        raise ValueError("Invalid nested target")
    p = replace(forecast.plan, hold=width, gap=forecast.plan.gap + delta // 2)
    if p.slices[:2] != forecast.plan.slices[:2]:
        raise ValueError("Moved the training blocks")
    skip = delta * forecast.plan.rate // 2000
    return replace(forecast, plan=p).evaluate(held[skip : len(held) - skip])


def predict(job):
    key, path, dest = job
    y, rate = sf.read(path, dtype="float32")
    if rate != DEFAULT.rate or y.ndim != 1:
        raise ValueError("Wrong audio format")
    options = tuple(Source(k) for k in PITCHES)
    observed = centers(len(y))
    rows = defaultdict(list)
    for pair in observed:
        for index, p in enumerate((DEFAULT, WIDE)):
            i = pair[index] - p.size // 2
            left, right, x = p.split(y[i : i + p.size])
            model = fit(left, right, options, plan=p)
            if index == 0:
                rows["near24"].append(model.evaluate(x).gains)
            else:
                for width in WIDTHS:
                    rows[f"wide{width}"].append(nested(model, x, width).gains)
    with dest.open("xb") as file:
        np.savez_compressed(file, times=observed, **rows)
    print(key[:9], len(observed), flush=True)


def inventory(dest, workers):
    audio = panel()
    base = dest / "predictions"
    jobs = [(k, w, base / (k + ".npz")) for k, w in audio.items()]
    intent = begin_run(
        Path.cwd(),
        dest,
        inputs=[*sources(), Path("scripts/phase_fit_horizon.py"), *audio.values()],
        outputs=[j[2] for j in jobs],
        output_dirs=[base],
        settings={
            "seed": SEED,
            "widths": WIDTHS,
            "sample_rate": DEFAULT.rate,
            "scope": "post-grade development, first half only",
            "primary": "signed minus phase-blind AP",
        },
    )
    base.mkdir()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(predict, jobs))
    digest = intent.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Predictions", digest, flush=True)


def labels(times, events):
    center = times / DEFAULT.rate
    interval = WIDE.size / (2 * DEFAULT.rate)
    active = np.zeros((len(times), len(PITCHES)), bool)
    stable = np.zeros_like(active)
    absent = np.ones_like(active)
    for n in events:
        if n.pitch in PITCHES:
            j = n.pitch - PITCHES[0]
            active[:, j] |= (n.start <= center) & (center < n.end)
            stable[:, j] |= (n.start <= center - interval) & (center + interval <= n.end)
            absent[:, j] &= (n.end <= center - interval) | (n.start >= center + interval)
    return active, stable, absent


def grade(src, seal, dest):
    from .chamber_data import DEVELOPMENT, panels, reference_files
    from .chamber_reference import load_reference
    from .phase_fit_grade import grid_summary
    from .revision_grade import contrast

    files = verify_run(Path.cwd(), src, seal)
    rows = panels()["dev"]
    targets = defaultdict(list)
    reports = []
    intent = begin_run(
        Path.cwd(),
        dest,
        inputs=[
            *sources(),
            *map(Path, files),
            src / "seal.json",
            *(
                Path("scripts") / (n + ".py")
                for n in (
                    "phase_fit_grade",
                    "phase_fit_horizon",
                    "revision_grade",
                    "chamber_reference",
                )
            ),
            *(p for r in rows for p in reference_files(r, DEVELOPMENT)),
        ],
        outputs=[dest / "report.json"],
        settings={"predictions": seal, "stable_seconds": 0.184},
    )
    for row in rows:
        key = row["files"][0]["sha256"]
        ref = load_reference(row, DEVELOPMENT, shift_controls=False)
        clip = {"key": key, "work": row["work"]}
        with np.load(src / "predictions" / (key + ".npz"), allow_pickle=False) as data:
            for i, kind in enumerate(("near", "wide")):
                options = {k: data[k] for k in data if k.startswith(kind)}
                block = (*labels(data["times"][:, i], ref.attacks), options)
                targets[kind].append(block)
                clip[kind] = grid_summary([block])
        reports.append(clip)
    summary = {k: grid_summary(v) for k, v in targets.items()}
    for kind, values in summary.items():
        by_work = {}
        for arm in values["scores"]:
            works = defaultdict(list)
            for x in reports:
                works[x["work"]].append(x[kind]["scores"][arm]["ap"])
            by_work[arm] = {"works": {k: np.mean(v) for k, v in works.items()}}
        values["contrasts"] = {}
        for width in WIDTHS if kind == "wide" else (24,):
            name = kind + str(width)
            for rival in ("blind", "magnitude"):
                values["contrasts"][name + "-" + rival] = contrast(
                    by_work[name + "_signed"], by_work[name + "_" + rival]
                )
    dump(dest / "report.json", {"clips": reports, **summary})
    digest = intent.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Grades", digest)
    for values in summary.values():
        for arm, m in values["scores"].items():
            print(arm, *[round(m[k] * 100, 2) for k in ("ap", "top", "near", "octave", "accepted")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    parser.add_argument("--grade", help="Only grade existing predictions with this SHA-256")
    args = parser.parse_args()
    if args.grade:
        grade(args.dest, args.grade, args.dest / "grade")
    else:
        inventory(args.dest, args.workers)
