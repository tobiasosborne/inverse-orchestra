"""Post-evaluation sensitivity to edit count using already frozen proposal rankings."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.provenance import begin_run, verify_run
from experiments.revision.calibration import Decision, apply, offered
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump
from .revision_crossfit import DEST
from .revision_data import CROSSFIT, _attack
from .revision_raw import ROOT

RATES = ((0.05, 0.0025), (0.1, 0.005), (0.2, 0.01), (0.35, 0.02), (0.5, 0.04))
METHODS = ("detector", "joint", "spectral", "signed", "wrong", "shift", "alone", "generic")
SEAL = "37b0c23a590cd2af0f27e6e0eab26d54ac3680256f23de4df02600755b47dc0c"
OUT = Path("outputs/revision/workloads")


def select(add, drop, p, rate):
    a, d = rate
    kept = sorted(add, key=lambda i: -p[i])[: round(a * len(add))]
    removed = sorted(drop, key=lambda i: p[i])[: round(d * len(drop))]
    return Decision(tuple(sorted(kept)), tuple(sorted(removed)))


def predict(job):
    prior, raw, output, key = job
    base = CROSSFIT / "predictions" / key
    score = Score.load(base / "unisons/ledger.json")
    clock = Clock.from_dict(
        json.loads((base / "attempt.json").read_text())["clocks"]["chamber"]["selected"]
    )
    notes = tuple(
        _attack(n) for n in json.loads((raw / "features" / key / "joint.json").read_text())["notes"]
    )
    add, drop = offered(score, notes)
    source = json.loads((prior / "predictions" / key / "report.json").read_text())
    seen = {Decision((), ()): {"path": "base"}}
    records = {}
    for i, rate in enumerate(RATES):
        for method in METHODS:
            name = f"{i}-{method}"
            choice = select(add, drop, source["scores"][method], rate)
            if choice not in seen:
                try:
                    candidate = apply(score, notes, choice, clock)
                    result = edition(candidate, output / key / name)
                    seen[choice] = {"path": name, "written": result["written"]}
                except Exception as exc:  # noqa: BLE001 - mark and grade each failure
                    seen[choice] = {"path": name, "failure": str(exc)}
            records[name] = {**seen[choice], **asdict(choice)}
    dump(output / key / "actions.json", records)


def freeze(src, seal, raw, dest, workers):
    outputs = verify_run(Path.cwd(), src, seal)
    spec = json.loads((src / "freeze.json").read_text())
    raw_files = verify_run(Path.cwd(), raw, spec["settings"]["raw"])
    keys = spec["settings"]["keys"]
    inputs = [
        *map(Path, outputs),
        *map(Path, raw_files),
        src / "seal.json",
        Path(__file__).relative_to(Path.cwd()),
    ]
    inputs.extend(
        Path(p) for p in spec["inputs"] if p.endswith(".py") or p.startswith(str(CROSSFIT))
    )
    base = dest / "predictions"
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[base / k / "actions.json" for k in keys],
        output_dirs=[base],
        settings={"scores": seal, "rates": RATES, "arms": list(METHODS)},
    )
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(predict, [(src, raw, base, key) for key in keys]))
    h = trial.seal()
    verify_run(Path.cwd(), dest, h)
    print("Predictions", h, flush=True)
    return h


def grade(job):
    from .chamber_data import DEVELOPMENT
    from .chamber_reference import load_reference
    from .revision_grade import grade_score

    r, raw, root = job
    k = r["files"][0]["sha256"]
    ref = load_reference(r, DEVELOPMENT, shift_controls=True)
    info = json.loads((root / k / "actions.json").read_text())
    mid = json.loads((raw / "features" / k / "joint.json").read_text())["cut"]
    baseline = grade_score(CROSSFIT / "predictions" / k / "unisons", ref, mid)
    cache = {"base": baseline}
    values = {}
    for arm, q in info.items():
        name = q["path"]
        if name not in cache:
            cache[name] = grade_score(None if "failure" in q else root / k / name, ref, mid)
        values[arm] = cache[name]
    return {
        "id": r["id"],
        "work": r["work"],
        "scores": values,
        "counts": {k: [len(v["add"]), len(v["drop"])] for k, v in info.items()},
        "failures": [k for k, v in info.items() if "failure" in v],
    }


def assess(dest, seal, raw, workers):
    from .chamber_data import DEVELOPMENT, panels, reference_files
    from .revision_grade import contrast, summarize

    outputs = verify_run(Path.cwd(), dest, seal)
    rows = panels()["dev"]
    target = dest / "grades"
    grading = begin_run(
        Path.cwd(),
        target,
        inputs=[
            dest / "seal.json",
            *map(Path, outputs),
            *(p for r in rows for p in reference_files(r, DEVELOPMENT)),
            Path(__file__).relative_to(Path.cwd()),
            Path("scripts/revision_grade.py"),
            Path("scripts/chamber_metrics.py"),
            Path("scripts/chamber_reference.py"),
        ],
        outputs=[target / "report.json"],
        settings={"predictions": seal},
    )
    with ProcessPoolExecutor(workers) as pool:
        clips = list(pool.map(grade, [(r, raw, dest / "predictions") for r in rows]))
    keys = clips[0]["scores"]
    metrics = (
        "late_pitch100",
        "late_section100",
        "nominal_absolute_section_onset",
        "nominal_absolute_section_span",
    )
    summary = {name: {k: summarize(clips, name, k) for k in metrics} for name in keys}
    comparisons = {}
    for j in range(len(RATES)):
        joint, prior = summary[f"{j}-joint"], summary[f"{j}-detector"]
        comparisons[j] = {k: contrast(joint[k], prior[k]) for k in metrics}
        counts = np.sum([r["counts"][f"{j}-joint"] for r in clips], axis=0)
        print(
            j,
            *counts,
            *[round(joint[k]["macro"] * 100, 3) for k in metrics],
            "gain",
            *[round(comparisons[j][k]["delta"] * 100, 3) for k in metrics],
        )
    dump(target / "report.json", {"clips": clips, "metrics": summary, "comparisons": comparisons})
    h = grading.seal()
    verify_run(Path.cwd(), target, h)
    print("Grades", h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=DEST)
    parser.add_argument("--seal", default=SEAL)
    parser.add_argument("--raw", type=Path, default=ROOT)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    digest = freeze(args.prior, args.seal, args.raw, args.dest, args.workers)
    assess(args.dest, digest, args.raw, args.workers)
