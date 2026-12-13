"""Grade signed MusicXML and report timing calibration on the exposed URMP panel."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.provenance import begin_run, verify_run
from scripts.chamber_data import DEVELOPMENT, GRADING, panels, reference_files
from scripts.chamber_meter_study import _reference_anchors
from scripts.chamber_metrics import grade_attacks, grade_musicxml, summarize_panel
from scripts.chamber_reference import load_reference
from scripts.metre_rank_data import OUT, catalog, dump
from symphony.score import Score

PRIMARY = "nominal_absolute_section_span"
METRICS = (
    "nominal_absolute_section_onset",
    PRIMARY,
    "elapsed_section_onset",
    "elapsed_section_span",
)


def one(job):
    row, root, source, directory = job
    reference = load_reference(row, root, shift_controls=True)
    truth = _reference_anchors(reference)
    t, q = truth.T
    attacks = Score.load(source[0]).attacks
    comparison = grade_attacks(attacks, reference)["section100"]
    report = json.loads((directory / "report.json").read_bytes())
    results, cache, timing = {}, {}, {}
    meter = reference.midi.signatures[0][1]
    for name, item in report["attempts"].items():
        clock = Clock.from_dict(item["clock"])
        residual = np.abs(clock.position(t) - q)
        timing[name] = {
            "meter": clock.meters[0],
            "bars": len(clock.meters),
            "within": float(np.mean(residual < 0.125)),
            "success": bool(clock.meters[0] == meter and np.mean(residual < 0.125) >= 0.5),
        }
        folder = item.get("folder")
        if folder not in cache:
            if folder is None:
                grades = grade_musicxml(None, reference)
            else:
                dest = directory / folder
                ledger = Score.load(dest / "ledger.json")
                if ledger.attacks != attacks:
                    raise ValueError("A score changed the submitted attack sequence")
                mapping = {c.code: (c.section, c.desk) for c in ledger.chairs}
                grades = grade_musicxml(dest / "concert.musicxml", reference, part_map=mapping)
            cache[folder] = {k: grades[k] for k in METRICS}
        results[name] = cache[folder]
    return {
        "grades": results,
        "timing": timing,
        "source_meter": meter,
        "source_bars": len(reference.midi.measures),
        "export_grid_unambiguous_spans": reference.midi.diagnostics[
            "export_grid_unambiguous_spans"
        ],
        "linked": len(truth),
        "section100": comparison,
        "confidence": [r["confidence"] for r in report["ranked"]],
        "failures": {k: r["failure"] for k, r in report["attempts"].items() if "failure" in r},
    }


def calibration(records, rows):
    counts = Counter(r["work"] for r in rows)
    weight = np.array([1 / counts[r["work"]] for r in rows])
    sample = [records[row["id"]] for row in rows]
    p = np.asarray([r["confidence"][0] for r in sample])
    success = np.array([[r["timing"][f"rank{i}"]["success"] for i in range(1, 6)] for r in sample])
    observed = success[:, 0]
    buckets = []
    for lo, hi in ((0, 0.55), (0.55, 0.75), (0.75, 1.01)):
        ix = (p >= lo) & (p < hi)
        if ix.any():
            buckets.append(
                {
                    "lower": lo,
                    "n": int(ix.sum()),
                    "estimate": float(np.average(p[ix], weights=weight[ix])),
                    "observed": float(np.average(observed[ix], weights=weight[ix])),
                }
            )
    return {
        "bins": buckets,
        "brier": float(np.average((p - observed) ** 2, weights=weight)),
        "timing_covered": {
            k: float(np.average(success[:, :k].any(1), weights=weight)) for k in (1, 3, 5)
        },
    }


def summarize(records, rows):
    def scores(key):
        return {r["id"]: records[r["id"]]["grades"][key] for r in rows}

    keys = records[rows[0]["id"]]["grades"]
    out = {}
    for name in keys:
        stats = summarize_panel(scores(name), rows, control=scores("chamber"))
        out[name] = stats
        print(name, *[round(stats["work_balanced"][k]["mean_f1"], 4) for k in METRICS])
    out["attacks"] = summarize_panel(
        {r["id"]: {"section100": records[r["id"]]["section100"]} for r in rows}, rows
    )
    out["confidence"] = calibration(records, rows)
    print(out["confidence"])
    return out


def grade(path, seal, out, workers):
    artifacts = verify_run(Path.cwd(), path, seal)
    sources = catalog()
    subsets = panels()
    data = [
        (r, DEVELOPMENT if split == "dev" else GRADING)
        for split, rows in subsets.items()
        for r in rows
    ]
    jobs = []
    files = []
    for row, root in data:
        key = row["files"][0]["sha256"]
        jobs.append((row, root, sources[key], path / "predictions" / key))
        files.extend(reference_files(row, root))
    run = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *artifacts,
            Path(__file__),
            "scripts/metre_rank_data.py",
            "experiments/conductor/clock.py",
            "symphony/score.py",
            "scripts/chamber_metrics.py",
            "scripts/chamber_reference.py",
            "scripts/chamber_meter_study.py",
            "scripts/beethoven_grade.py",
            "scripts/chamber_data.py",
            "benchmarks/urmp.json",
            path / "seal.json",
            *files,
        ],
        outputs=[out / "recordings.json", out / "summary.json"],
        settings={"prediction_seal": seal, "development": True, "metric": PRIMARY},
    )
    with ProcessPoolExecutor(workers) as executor:
        records = {
            row["id"]: report
            for (row, _), report in zip(data, executor.map(one, jobs), strict=True)
        }
    dump(out / "recordings.json", records)
    study = {}
    for name, rows in [*subsets.items(), ("all", [r for r, _ in data])]:
        print(name)
        study[name] = summarize(records, rows)
    dump(out / "summary.json", study)
    print("Grade seal", run.seal())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--predictions", type=Path, default=OUT / "final")
    p.add_argument("--out", type=Path, default=OUT / "grade")
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    a = p.parse_args()
    grade(a.predictions, a.seal, a.out, a.workers)
