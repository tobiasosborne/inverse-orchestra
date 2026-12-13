"""Read the section labels only after checking every recording and method."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.part_motion.predict import ARMS
from experiments.provenance import _write_record, begin_run, file_sha256, verify_run
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.grade import summarize
from orchestra.parts import PARTS

from .corroboration_grade import edits, grade
from .part_motion_predict import PIN, PREDICTED, info
from .sections_audio import bsed

PREVIOUS = Path("outputs/corroboration/grade")
RECEIPT = "5776e04852809a1316afd29c9eb454e75a980301f1d1c3ab90f2a5ad334ace49"
MEASURES = ("section100", "section50", "pitch100", "pitch50", "release")


def summarize_panel(records):
    if len(records) != 32 or any(set(row) != set(ARMS) for row in records):
        raise ValueError("Missing or incomplete recording")
    summary = {}
    for name in ARMS:
        data = [r[name] for r in records]
        results = {}
        for field in MEASURES:
            values = np.array([v[field] for v in data])
            means = np.array([summarize(v)["f1"] for v in values]).reshape(8, 4).mean(axis=1)
            results[field] = {
                "pooled": summarize(values.sum(axis=0)),
                "excerpt": means.tolist(),
                "mean": float(means.mean()),
            }
        parts = np.sum([v["parts"] for v in data], axis=0)
        if not np.array_equal(parts.sum(axis=0), np.sum([v["section100"] for v in data], axis=0)):
            raise ValueError("Per-section measures do not reconcile")
        results["parts"] = {
            part.name: summarize(row)
            for part, row in zip(PARTS, parts, strict=True)
            if row[1] + row[2]
        }
        results["changes"] = {k: sum(r["edits"][k] for r in data) for k in data[0]["edits"]}
        summary[name] = results
    pairing = {}
    draws = np.random.default_rng(1843).integers(8, size=(20000, 8))
    for a, b in (
        *(("both", n) for n in ("single", "local", "line", "echo", "no_path", "no_motif", "sham")),
        ("labels", "single"),
        ("labels", "local_labels"),
        ("assisted", "three"),
    ):
        delta = np.array(summary[a]["section100"]["excerpt"]) - summary[b]["section100"]["excerpt"]
        pairing[f"{a} - {b}"] = {
            "mean": float(delta.mean()),
            "positive": int((delta > 0).sum()),
            "interval": np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
        }
    return {"summary": summary, "paired": pairing}


def run(folder, seal, out):
    inputs = verify_run(Path.cwd(), folder, seal)
    settings = json.loads((folder / "freeze.json").read_bytes())["settings"]
    prior = verify_run(Path.cwd(), PREVIOUS, RECEIPT)
    waves = bsed()[48:]
    keys = [file_sha256(w) for w in waves]
    predictions = [folder / (k + ".npz") for k in keys]
    if (
        settings["keys"] != keys
        or len(keys) != 32
        or len(set(keys)) != 32
        or settings["evidence"] != PIN
        or set(map(str, predictions)) != set(inputs)
        or settings["primary"] != "both"
        or settings["controls"] != list(ARMS)
    ):
        raise ValueError("Wrong movement subset or files")
    report = out / "grades.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            "scripts/corroboration_grade.py",
            "scripts/part_motion_predict.py",
            "experiments/part_motion/predict.py",
            "experiments/provenance/__init__.py",
            "scripts/sections_audio.py",
            "orchestra/corpus.py",
            "orchestra/grade.py",
            "orchestra/parts.py",
            "benchmarks/part-motion.md",
            folder / "seal.json",
            folder / "freeze.json",
            *inputs,
            PREVIOUS / "seal.json",
            *prior,
            *waves,
            *(ANNOTATIONS / (w.stem + ".csv") for w in waves),
        ],
        outputs=[report],
        settings=info(forecast=seal, primary="both", seed=1843, draws=20000),
    )
    previous = json.loads((PREVIOUS / "grades.json").read_bytes())["recordings"]
    records = {}
    for k, path, wav in zip(keys, predictions, waves, strict=True):
        truth = reference(wav)[0]
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != set(ARMS):
                raise ValueError("Incomplete controls")
            row = {n: grade(truth, data[n]) for n in ARMS}
            for n in ("single", "three"):
                if any(previous[k][n][m] != row[n][m] for m in (*MEASURES, "parts")):
                    raise ValueError("A published control failed reproduction")
            for n in ARMS:
                base = "three" if n in ("three", "assisted") else "single"
                row[n]["edits"] = edits(data[base], data[n], row[base], row[n])
        for fixed in ("labels", "local_labels"):
            if (
                row[fixed]["pitch100"] != row["single"]["pitch100"]
                or row[fixed]["pitch50"] != row["single"]["pitch50"]
            ):
                raise ValueError("Pitch results changed on relabeling")
        records[k] = row
    result = summarize_panel(list(records.values()))
    _write_record(report, {**result, "recordings": records})
    stamp = frozen.seal()
    verify_run(Path.cwd(), out, stamp)
    print("Grade seal", stamp)
    for name, reading in result["summary"].items():
        print(name, *[round(100 * reading[m]["mean"], 3) for m in MEASURES], reading["changes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("forecast_seal")
    p.add_argument("--forecast", type=Path, default=PREDICTED)
    p.add_argument("--out", type=Path, default=Path("outputs/part-motion/grade"))
    a = p.parse_args()
    run(a.forecast, a.forecast_seal, a.out)
