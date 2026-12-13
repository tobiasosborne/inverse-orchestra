"""Grade every target recording after verifying all predictions and controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.grade import counts, summarize
from orchestra.parts import PARTS

from .corroboration_predict import ARMS, PRIMARY
from .duet_data import dump
from .sections_audio import bsed


def grade(reference, estimate):
    if (
        estimate.ndim != 2
        or estimate.shape[1] != 6
        or not np.isfinite(estimate).all()
        or len(estimate) != len(np.unique(estimate[:, [3, 4]], axis=0))
    ):
        raise ValueError("Malformed recording, or a duplicate section at a proposal")
    return {
        "section100": counts(reference, estimate).tolist(),
        "pitch100": counts(reference, estimate, section=False).tolist(),
        "section50": counts(reference, estimate, tol=0.05).tolist(),
        "pitch50": counts(reference, estimate, tol=0.05, section=False).tolist(),
        "release": counts(reference, estimate, offset=True).tolist(),
        "parts": [
            counts(reference[reference[:, 3] == k], estimate[estimate[:, 3] == k]).tolist()
            for k in range(len(PARTS))
        ],
    }


def edits(before, after, old, new):
    a, b = ({tuple(row) for row in z[:, [3, 4]]} for z in (before, after))
    return {
        "added": len(b - a),
        "removed": len(a - b),
        "net_hits": new["section100"][0] - old["section100"][0],
    }


def aggregate(rows):
    if not rows or len(rows) % 4 or any(set(row) != set(ARMS) for row in rows):
        raise ValueError("All groups need four performances in every condition")
    n = len(rows) // 4
    stats = {}
    for name in ARMS:
        group = [r[name] for r in rows]
        metrics = {}
        for m in ("section100", "section50", "pitch100", "pitch50", "release"):
            raw = np.asarray([r[m] for r in group])
            by_work = np.array([summarize(t)["f1"] for t in raw]).reshape(n, 4).mean(axis=1)
            metrics[m] = {
                "pooled": summarize(raw.sum(axis=0)),
                "by_excerpt": by_work.tolist(),
                "mean": float(by_work.mean()),
            }
        parts = np.sum([r["parts"] for r in group], axis=0)
        if not np.array_equal(parts.sum(axis=0), np.sum([r["section100"] for r in group], axis=0)):
            raise ValueError("Inconsistent per-section counts")
        metrics["sections"] = {
            p.name: summarize(t) for p, t in zip(PARTS, parts, strict=True) if t[1] + t[2]
        }
        metrics["edits"] = {k: sum(r["edits"][k] for r in group) for k in group[0]["edits"]}
        stats[name] = metrics
    index = np.random.default_rng(1843).integers(n, size=(20000, n))
    paired = {}
    for system, original in (
        (PRIMARY, "single"),
        (PRIMARY, "self_three"),
        ("one", "single"),
        ("one", "self"),
        ("three", "one"),
        ("self", "single"),
        ("natural_self", "single"),
    ):

        def score(name):
            return np.array(stats[name]["section100"]["by_excerpt"])

        delta = score(system) - score(original)
        paired[system + " - " + original] = {
            "mean": float(delta.mean()),
            "positive": int((delta > 0).sum()),
            "interval": np.percentile(delta[index].mean(axis=1), [2.5, 97.5]).tolist(),
        }
    return {"measures": stats, "paired": paired}


def run(prediction, digest, out):
    inputs = verify_run(Path.cwd(), prediction, digest)
    wavs = bsed()[40:]
    panel = prediction / "panel.json"
    if str(panel) not in inputs:
        raise ValueError("No recording order")
    manifest = json.loads(panel.read_bytes())
    keys = [file_sha256(w) for w in wavs]
    if [v["audio"] for v in manifest] != keys or len(keys) != 40 or len(set(keys)) != 40:
        raise ValueError("Missing or repeated audio")
    report = out / "grades.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            "scripts/corroboration_predict.py",
            "scripts/sections_audio.py",
            "scripts/duet_data.py",
            "orchestra/corpus.py",
            "orchestra/grade.py",
            "orchestra/parts.py",
            "benchmarks/corroboration.md",
            prediction / "seal.json",
            *inputs,
            *wavs,
            *(ANNOTATIONS / (w.stem + ".csv") for w in wavs),
        ],
        outputs=[report],
        settings={"forecast": digest, "primary": PRIMARY, "stage": "development"},
    )
    rows = []
    for path, k, meta in zip(wavs, keys, manifest, strict=True):
        src = prediction / (k + ".npz")
        if str(src) not in inputs:
            raise ValueError("Unsealed estimate")
        notes = reference(path)[0]
        with np.load(src, allow_pickle=False) as data:
            if set(data.files) != set(ARMS):
                raise ValueError("Incomplete panel")
            estimates = dict(data)
        gradebook = {name: grade(notes, table) for name, table in estimates.items()}
        for name, record in gradebook.items():
            if len(estimates[name]) != meta["emitted"][name]:
                raise ValueError("Recording count mismatch")
            record["edits"] = edits(
                estimates["single"], estimates[name], gradebook["single"], record
            )
        rows.append(gradebook)
    result = {
        "calibration": aggregate(rows[:8]),
        "later": aggregate(rows[8:]),
        "recordings": dict(zip(keys, rows, strict=True)),
    }
    dump(report, result)
    signature = frozen.seal()
    verify_run(Path.cwd(), out, signature)
    for name, m in result["later"]["measures"].items():
        print(
            name,
            *[
                round(m[k]["mean"] * 100, 3)
                for k in ("section100", "section50", "pitch100", "pitch50", "release")
            ],
            m["section100"]["pooled"]["correct"],
            m["section100"]["pooled"]["predicted"],
            m["edits"],
        )
    print(result["later"]["paired"])
    print("Grade seal", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("forecast", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.forecast, args.seal, args.out)
