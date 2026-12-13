"""Section discrimination conditional on pitch, and actual score changes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run

from .chamber_data import DEVELOPMENT, panels, reference_files
from .chamber_reference import load_reference
from .duet_data import dump
from .revision_data import CROSSFIT
from .revision_grade import contrast, grade_score, summarize
from .revision_voices import DEST, OUT, answers


def readout(job):
    row, features, pred = job
    key = row["files"][0]["sha256"]
    folder = pred / key
    saved = json.loads((folder / "report.json").read_text())
    raw = json.loads((features / key / "raw.json").read_text())
    truth = load_reference(row, DEVELOPMENT, shift_controls=True)
    ids, reference = answers(features, key, truth)
    sections = np.array([v["section"] for v in raw["seats"]])
    match = sections[:, None] == sections
    metric = {}
    for arm, p in saved["probabilities"].items():
        estimate = np.array(p)[ids]
        guess = (estimate @ match).argmax(1)
        correct = reference[np.arange(len(guess)), guess]
        probability = np.sum(reference * estimate, axis=1)
        metric[arm] = {
            "total": len(ids),
            "correct": int(correct.sum()),
            "accuracy": correct.mean(),
            "log_loss": -np.log(probability.clip(1e-12)).mean(),
        }
    first = grade_score(CROSSFIT / "predictions" / key / "unisons", truth, raw["cut"])
    done = {"base": first}
    result = {"base": first}
    counts = {"base": 0}
    for arm, info in saved["methods"].items():
        name = info["path"]
        if name not in done:
            loc = folder / name if "failure" not in info else None
            done[name] = grade_score(loc, truth, raw["cut"])
        result[arm] = done[name]
        counts[arm] = len(info["changes"])
    return {
        "id": row["id"],
        "key": key,
        "work": row["work"],
        "sources": truth.diagnostics["sha256"],
        "scores": result,
        "changes": counts,
        "classification": metric,
        "failures": [k for k, v in saved["methods"].items() if "failure" in v],
    }


def grade(predicted, seal, src, dest, workers):
    outputs = verify_run(Path.cwd(), predicted, seal)
    spec = json.loads((predicted / "freeze.json").read_text())
    raw = verify_run(Path.cwd(), src, spec["settings"]["features"])
    rows = panels()["dev"]
    inputs = [
        predicted / "seal.json",
        *map(Path, outputs),
        *map(Path, raw),
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_grade.py"),
        Path("scripts/revision_voices.py"),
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
    jobs = [(r, src / "features", predicted / "predictions") for r in rows]
    with ProcessPoolExecutor(workers) as pool:
        clips = list(pool.map(readout, jobs))
    first = clips[0]
    by_method = {
        k: {m: summarize(clips, k, m) for m in first["scores"][k]} for k in first["scores"]
    }
    paired = {
        k: {m: contrast(score, by_method[k][m]) for m, score in by_method["protected"].items()}
        for k in (
            "base",
            "match_detector",
            "match_signed",
            "match_spectral",
            "match_shift",
            "match_wrong",
        )
    }
    conditional = {}
    for k in first["classification"]:
        correct = sum(r["classification"][k]["correct"] for r in clips)
        total = sum(r["classification"][k]["total"] for r in clips)
        loss = sum(
            r["classification"][k]["total"] * r["classification"][k]["log_loss"] for r in clips
        )
        conditional[k] = {
            "total": total,
            "correct": correct,
            "pooled": correct / total,
            "log_loss": loss / total,
        }
    dump(
        dest / "report.json",
        {"clips": clips, "metrics": by_method, "paired": paired, "classification": conditional},
    )
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Grades", digest)
    for k, v in conditional.items():
        print(
            "conditional",
            k,
            v["correct"],
            v["total"],
            round(100 * v["pooled"], 2),
            round(v["log_loss"], 4),
        )
    for k, m in by_method.items():
        print(
            k,
            sum(r["changes"][k] for r in clips),
            *(
                round(100 * m[j]["macro"], 3)
                for j in (
                    "late_section100",
                    "nominal_absolute_section_onset",
                    "nominal_absolute_section_span",
                )
            ),
            *(m[j]["pooled"]["correct"] for j in ("section100", "nominal_absolute_section_span")),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seal")
    parser.add_argument("--predictions", type=Path, default=OUT)
    parser.add_argument("--features", type=Path, default=DEST / "measure")
    parser.add_argument("--dest", type=Path, default=Path("outputs/revision/voice-grade"))
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    grade(args.predictions, args.seal, args.features, args.dest, args.workers)
