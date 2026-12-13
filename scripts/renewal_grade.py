"""Audit new attacks in a sustain, with the original onsets and parts held fixed."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.provenance import _write_record, begin_run, file_sha256, verify_run
from experiments.renewal.read import ARMS
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.grade import summarize
from orchestra.parts import PARTS

from .corroboration_grade import grade
from .part_motion_grade import MEASURES, PREVIOUS, RECEIPT
from .renewal_predict import FORECAST, settings
from .sections_audio import bsed


def audit(rows, original):
    previous = rows[rows[:, 4] >= 0]
    if not np.array_equal(previous[:, [0, 2, 3, 4, 5]], original[:, [0, 2, 3, 4, 5]]) or np.any(
        previous[:, 1] > original[:, 1]
    ):
        raise ValueError("An existing attack changed")
    if np.any(rows[:, 1] <= rows[:, 0]):
        raise ValueError("Nonpositive gate")
    for x in rows[rows[:, 4] < 0]:
        same = (original[:, 2] == x[2]) & (original[:, 3] == x[3])
        if not np.any(same & (original[:, 0] < x[0]) & (original[:, 1] >= x[1])) or np.any(
            abs(original[same, 0] - x[0]) <= 0.10000001
        ):
            raise ValueError("New attack lies outside a held note")
    return int(np.sum(previous[:, 1] < original[:, 1]))


def totals(items):
    if len(items) != 32:
        raise ValueError("Expected 32 recordings")
    draws = np.random.default_rng(5241).integers(8, size=(20000, 8))
    result = {}
    for k in ARMS:
        rows = [v[k] for v in items]
        entry = {}
        for m in MEASURES:
            tallies = np.asarray([r[m] for r in rows]).reshape(8, 4, 3)
            values = np.array([[summarize(t)["f1"] for t in group] for group in tallies]).mean(
                axis=1
            )
            entry[m] = {
                "pooled": summarize(tallies.sum(axis=(0, 1))),
                "mean": float(values.mean()),
                "without14": float(np.delete(values, 1).mean()),
                "excerpts": values.tolist(),
                "counts": tallies.sum(axis=1).tolist(),
            }
        entry["parts"] = {
            p.name: summarize(count)
            for p, count in zip(PARTS, np.sum([r["parts"] for r in rows], axis=0), strict=True)
        }
        entry["shortened"] = sum(r["shortened"] for r in rows)
        entry["budget_delta"] = [
            r["section100"][1] - v["full"]["section100"][1]
            for r, v in zip(rows, items, strict=True)
        ]
        result[k] = entry
    for v in result.values():
        delta = np.array(result["full"]["section100"]["excerpts"]) - v["section100"]["excerpts"]
        v["full_minus_this"] = {
            "positive": int((delta > 0).sum()),
            "mean": float(delta.mean()),
            "interval": np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
        }
    return result


def run(folder, seal, out):
    inputs = verify_run(Path.cwd(), folder, seal)
    spec = json.loads((folder / "freeze.json").read_bytes())["settings"]
    waves = bsed()[48:]
    keys = [file_sha256(w) for w in waves]
    filenames = [folder / (k + ".npz") for k in keys]
    if (
        len(set(keys)) != 32
        or spec["keys"] != keys
        or set(map(str, filenames)) != set(inputs)
        or spec["arms"] != list(ARMS)
        or spec["primary"] != "full"
        or spec["cutoff"] != 0.45
    ):
        raise ValueError("Different panel")
    previous = verify_run(Path.cwd(), PREVIOUS, RECEIPT)
    dest = out / "grades.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            "scripts/corroboration_grade.py",
            "scripts/part_motion_grade.py",
            "scripts/part_motion_predict.py",
            "scripts/sections_audio.py",
            "scripts/renewal_predict.py",
            "experiments/renewal/read.py",
            "experiments/provenance/__init__.py",
            "orchestra/corpus.py",
            "orchestra/grade.py",
            "orchestra/parts.py",
            "benchmarks/renewal.md",
            *waves,
            *(ANNOTATIONS / (w.stem + ".csv") for w in waves),
            *inputs,
            folder / "seal.json",
            folder / "freeze.json",
            *previous,
            PREVIOUS / "seal.json",
        ],
        outputs=[dest],
        settings=settings(forecast=seal, seed=5241, draws=20000),
    )
    old = json.loads((PREVIOUS / "grades.json").read_bytes())["recordings"]
    reports = {}
    for path, w, k in zip(filenames, waves, keys, strict=True):
        truth = reference(w)[0]
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(ARMS):
                raise ValueError("Missing or altered arm")
            prior = data["single"]
            table = {}
            for name in ARMS:
                rows = data[name]
                changed = audit(rows, prior)
                table[name] = grade(truth, rows) | {"shortened": changed}
            if any(table["single"][m] != old[k]["single"][m] for m in (*MEASURES, "parts")):
                raise ValueError("Failed to reproduce historical single reading")
            reports[k] = table
    combined = totals(list(reports.values()))
    _write_record(dest, {"summary": combined, "recordings": reports})
    digest = frozen.seal()
    verify_run(Path.cwd(), out, digest)
    print("Renewal grade seal", digest)
    for k, v in combined.items():
        print(
            k,
            *[round(v[m]["mean"] * 100, 3) for m in MEASURES],
            v["section100"]["pooled"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("forecast_seal")
    p.add_argument("--forecast", type=Path, default=FORECAST)
    p.add_argument("--out", type=Path, default=Path("outputs/renewal/grade"))
    a = p.parse_args()
    run(a.forecast, a.forecast_seal, a.out)
