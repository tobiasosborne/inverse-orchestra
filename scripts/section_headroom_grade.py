"""Audit section coverage and measure sealed additions against the published BSED controls."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.section_headroom.audit import ARMS, diagnose
from experiments.section_headroom.propose import BUDGETS, METHODS, PRIMARY
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.grade import summarize
from orchestra.parts import NTRAIN, PARTS

from .duet_data import dump
from .section_headroom_predict import DEST, FIRST, SEAL
from .sections_audio import bsed

PREDICTED = "1897dc9bff11e2e08d290a7e064d6a682fd6f8e5a207385609b978e74645943d"
PREVIOUS = Path("outputs/corroboration/grade")
RECEIPT = "5776e04852809a1316afd29c9eb454e75a980301f1d1c3ab90f2a5ad334ace49"
OUTPUT = Path("outputs/section-headroom/study")
SEED = 1843
DRAWS = 20000


def grade(job):
    wav, key, folder, expected = job
    with np.load(folder / (key + ".npz"), allow_pickle=False) as data:
        ref = reference(wav)[0]
        tables = dict(data)
    study = diagnose(ref, tables)
    for arm in ARMS:
        if study["metrics"][arm] != expected[arm]["section100"]:
            raise ValueError("Published counts changed")
        if study["by_section"][arm] != [s[0] for s in expected[arm]["parts"][:NTRAIN]]:
            raise ValueError("Published section totals changed")
    for rate in BUDGETS:
        if len({study["transfers"][f"{k}_{round(rate * 100)}"]["n"] for k in METHODS}) != 1:
            raise ValueError("Matched budgets differ")
    return study


def collapse(listing):
    return {k: np.sum([r[k] for r in listing], axis=0).tolist() for k in listing[0]}


def summarize_counts(items):
    values = np.array([summarize(row)["f1"] for row in items])
    return {
        "pooled": summarize(np.sum(items, axis=0)),
        "mean": float(values.mean()),
        "excerpt_f1": values.reshape(-1, 4).mean(axis=1).tolist(),
    }


def totals(rows):
    by_section = collapse([r["by_section"] for r in rows])
    summary = {name: sum(v) for name, v in by_section.items()}
    appendix = {k: collapse([v["doublings"][k] for v in rows]) for k in rows[0]["doublings"]}
    metrics = {
        name: summarize_counts([v["metrics"][name] for v in rows]) for name in rows[0]["metrics"]
    }
    caps = collapse([r["fixed_slots"] for r in rows])
    actions = {}
    for m in rows[0]["transfers"]:
        items = [r["transfers"][m] for r in rows]
        result = collapse(items)
        for key in ("section", "pitch"):
            result[key] = summarize_counts([r[key] for r in items])
        actions[m] = result
    groups = {}
    for k in ("Brass", "Winds", "Strings", "Percussion"):
        groups[k] = {
            name: int(sum(v[i] for i, part in enumerate(PARTS[:NTRAIN]) if part.family == k))
            for name, v in by_section.items()
        }
    return {
        "references": summary,
        "by_section": by_section,
        "by_family": groups,
        "doublings": appendix,
        "fixed_slots": caps,
        "metrics": metrics,
        "transfers": actions,
        "pool_size": sum(r["pool_size"] for r in rows),
        "raw_size": sum(r["raw_size"] for r in rows),
    }


def contrast(summary):
    rng = np.random.default_rng(SEED)
    methods = {k: v["section"]["excerpt_f1"] for k, v in summary["transfers"].items()}
    methods["three"] = summary["metrics"]["three"]["excerpt_f1"]
    draws = rng.integers(8, size=(DRAWS, 8))

    def compare(k, j):
        diff = np.array(methods[k]) - methods[j]
        return {
            "mean": float(np.mean(diff)),
            "positive": int(sum(diff > 0)),
            "interval": np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
        }

    result = {}
    for rate in BUDGETS:
        n = round(rate * 100)
        key = f"combined_{n}"
        result[key] = {
            v: compare(key, v)
            for v in ("three", f"peer_{n}", f"acoustic_{n}", f"shift_{n}", f"wrong_local_{n}")
        }
    return result


def run(folder, seal, out, workers):
    files = verify_run(Path.cwd(), folder, seal)
    spec = json.loads((folder / "freeze.json").read_text())["settings"]
    prior = verify_run(Path.cwd(), PREVIOUS, RECEIPT)
    if (
        spec["original"] != SEAL
        or json.loads((PREVIOUS / "freeze.json").read_text())["settings"]["forecast"] != SEAL
    ):
        raise ValueError("Different historical panel")
    keys = spec["keys"]
    wavs = bsed()[48:]
    if keys != [file_sha256(p) for p in wavs] or len(keys) != 32:
        raise ValueError("Unexpected recordings")
    answers = [ANNOTATIONS / (p.stem + ".csv") for p in wavs]
    source = [
        Path(k)
        for k in (
            "orchestra/corpus.py",
            "orchestra/grade.py",
            "orchestra/parts.py",
            "experiments/sections/detect.py",
            "experiments/provenance/__init__.py",
            "scripts/sections_audio.py",
            "scripts/duet_data.py",
            "scripts/section_headroom_predict.py",
            "scripts/section_headroom_grade.py",
        )
    ]
    target = out / "report.json"
    job = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *source,
            *sorted(Path("experiments/section_headroom").glob("*.py")),
            *answers,
            *map(Path, files),
            *map(Path, prior),
            folder / "seal.json",
            PREVIOUS / "seal.json",
            FIRST / "seal.json",
        ],
        outputs=[target],
        settings={
            "predictions": seal,
            "published": RECEIPT,
            "scope": "development",
            "metric": "section100",
            "primary_additions": "combined",
            "rate": PRIMARY,
            "draws": DRAWS,
            "seed": SEED,
        },
    )
    historical = json.loads((PREVIOUS / "grades.json").read_text())
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(
                grade,
                [
                    (p, k, folder / "tables", historical["recordings"][k])
                    for p, k in zip(wavs, keys, strict=True)
                ],
            )
        )
    summary = totals(rows)
    for name in ARMS:
        prior = historical["later"]["measures"][name]["section100"]
        now = summary["metrics"][name]
        if now["pooled"] != prior["pooled"] or not np.allclose(
            now["excerpt_f1"], prior["by_excerpt"], atol=1e-12
        ):
            raise ValueError("Different published averages")
    if summary["pool_size"] != 14153 or summary["references"]["total"] != 12260:
        raise ValueError("Panel coverage changed")
    record = {
        "total": summary,
        "contrast": contrast(summary),
        "sections": [p.name for p in PARTS[:NTRAIN]],
        "excerpts": {str(13 + i): totals(rows[4 * i : 4 * i + 4]) for i in range(8)},
        "recordings": dict(zip(keys, rows, strict=True)),
    }
    dump(target, record)
    h = job.seal()
    verify_run(Path.cwd(), out, h)
    print("Grade", h)
    print("Fixed counts", summary["fixed_slots"])
    print("References", summary["references"])
    for k, v in summary["transfers"].items():
        print(k, v["n"], v["hits"], v["absent_hits"], round(v["section"]["mean"] * 100, 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=DEST)
    p.add_argument("--seal", default=PREDICTED)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    args = p.parse_args()
    run(args.predictions, args.seal, args.out, args.workers)
