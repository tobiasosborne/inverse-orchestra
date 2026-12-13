"""Measure natural interior boundaries and their contribution to the written list."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run

from .chamber_data import DEVELOPMENT, panels, reference_files
from .chamber_reference import load_reference
from .duet_data import dump
from .revision_crossgrade import calibration
from .revision_data import CROSSFIT
from .revision_grade import contrast, grade_score, summarize
from .revision_split_fit import target
from .revision_split_round import ROOT
from .revision_splits import DEST

SEAL = "ab18a877ba7ebaddb0f5acd62c4a483801065b82f496f9e65a7c5e5d3c86c0f7"
REPORT = Path("outputs/revision/reset-grade")


def grade(job):
    row, features, pred = job
    k = row["files"][0]["sha256"]
    raw = json.loads((features / (k + ".json")).read_text())
    folder = pred / k
    state = json.loads((folder / "report.json").read_text())
    if state["key"] != k:
        raise ValueError("Mismatched acoustic prediction")
    truth = load_reference(row, DEVELOPMENT, shift_controls=True)
    reference = target(raw, truth.attacks)
    baseline = CROSSFIT / "predictions" / k / "unisons"
    done = {"base": grade_score(baseline, truth, raw["cut"])}
    result = {"base": done["base"]}
    sizes = {"base": 0}
    for arm, info in state["methods"].items():
        name = info["path"]
        if name not in done:
            loc = folder / name if "failure" not in info else None
            done[name] = grade_score(loc, truth, raw["cut"])
        result[arm] = done[name]
        sizes[arm] = len(info["add"])
    return {
        "key": k,
        "id": row["id"],
        "work": row["work"],
        "sources": truth.diagnostics["sha256"],
        "scores": result,
        "edits": sizes,
        "labels": reference.tolist(),
        "probabilities": state["scores"],
        "failures": [arm for arm, info in state["methods"].items() if "failure" in info],
    }


def run(predicted, seal, raw, dest, workers):
    outputs = verify_run(Path.cwd(), predicted, seal)
    spec = json.loads((predicted / "freeze.json").read_text())
    measurements = verify_run(Path.cwd(), raw, spec["settings"]["raw"])
    rows = panels()["dev"]
    if {r["files"][0]["sha256"] for r in rows} != set(spec["settings"]["keys"]):
        raise ValueError("Changed evaluation panel")
    inputs = [
        predicted / "seal.json",
        *map(Path, outputs),
        *map(Path, measurements),
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_split_fit.py"),
        Path("scripts/revision_train.py"),
        Path("scripts/revision_grade.py"),
        Path("scripts/revision_crossgrade.py"),
        Path("scripts/chamber_reference.py"),
        Path("scripts/chamber_metrics.py"),
        Path("scripts/beethoven_grade.py"),
        *(p for r in rows for p in reference_files(r, DEVELOPMENT)),
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "report.json"],
        settings={"predictions": seal},
    )
    jobs = [(r, raw / "features", predicted / "predictions") for r in rows]
    with ProcessPoolExecutor(workers) as pool:
        clips = list(pool.map(grade, jobs))
    first = clips[0]
    by_method = {
        k: {m: summarize(clips, k, m) for m in first["scores"][k]} for k in first["scores"]
    }
    paired = {
        k: {m: contrast(score, by_method[k][m]) for m, score in by_method["protected"].items()}
        for k in (
            "base",
            "match_detector",
            "match_flux",
            "match_signed",
            "match_power",
            "match_shift",
            "match_wrong",
        )
    }
    estimates = {}
    actual = np.concatenate([r["labels"] for r in clips])
    for arm in first["probabilities"]:
        p = np.concatenate([r["probabilities"][arm] for r in clips])
        estimates[arm] = calibration(actual, p)
    dump(
        dest / "report.json",
        {"clips": clips, "metrics": by_method, "paired": paired, "calibration": estimates},
    )
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Grades", digest)
    for k, m in by_method.items():
        changes = sum(r["edits"][k] for r in clips)
        print(
            k,
            changes,
            *(
                round(100 * m[j]["macro"], 3)
                for j in (
                    "late_pitch100",
                    "late_section100",
                    "nominal_absolute_section_onset",
                    "nominal_absolute_section_span",
                )
            ),
            *(
                m[j]["pooled"]["correct"]
                for j in ("pitch100", "section100", "nominal_absolute_section_span")
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=ROOT)
    parser.add_argument("--seal", default=SEAL)
    parser.add_argument("--features", type=Path, default=DEST)
    parser.add_argument("--dest", type=Path, default=REPORT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.predictions, args.seal, args.features, args.dest, args.workers)
