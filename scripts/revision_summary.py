"""Post-grade diagnostics of marginal edit opportunities, clustered by work."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.provenance import begin_run, verify_run
from experiments.revision.challenge import CONTROLS

from .duet_data import dump
from .revision_bank import BANK, load
from .revision_grade import DEST
from .revision_round import BANK_SEAL

GRADES = "307bc2fdfcbb51287507ee6a9067c91fb9590ec477a6531f8920f72c0cc20729"
OUT = Path("outputs/revision/ranking")


def resample(y, score, weights):
    """Weighted average precision with ties entering at a common threshold."""
    order = np.argsort(-score, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]
    weight = weights[:, order]
    count = np.cumsum(weight, axis=1)[:, ends]
    hits = np.cumsum(weight * y[order], axis=1)[:, ends]
    precision = hits / np.maximum(count, 1)
    numerator = np.sum(np.diff(hits, axis=1, prepend=0) * precision, axis=1)
    return np.where(hits[:, -1] > 0, numerator / np.maximum(hits[:, -1], 1), np.nan)


def analyze(clips, bank, draws):
    arms = ("detector", *CONTROLS)
    values = {k: [] for k in arms}
    work = sorted({c["work"] for c in clips})
    labels = []
    for r in clips:
        key = r["key"]
        for arm in CONTROLS:
            edits, study = load(bank, key, arm)
            values[arm].extend(s.improvement for s in study.trials)
            if arm == "joint":
                values["detector"].extend(e.prior for e in edits)
        labels.extend((work.index(r["work"]), info) for info in r["offers"])
    summary = {}
    sample = np.random.default_rng(6251).integers(len(work), size=(draws, len(work)))
    importance = np.eye(len(work), dtype=np.int16)[sample].sum(axis=1)
    for k in ("add", "drop", "pitch", "part"):
        indices = [i for i, (_, info) in enumerate(labels) if info["kind"] == k]
        y = np.array(
            [
                labels[i][1]["pitch"] == 0
                if k == "drop"
                else labels[i][1]["section" if k == "part" else "pitch"] > 0
                for i in indices
            ]
        )
        report = {"opportunities": len(y), "positive": int(y.sum()), "ranking": {}}
        boot = {}
        for arm, raw in values.items():
            score = np.asarray(raw)[indices]
            report["ranking"][arm] = {
                "average_precision": average_precision_score(y, score),
                "auc": roc_auc_score(y, score),
            }
            if k == "add":
                weights = importance[:, [labels[i][0] for i in indices]]
                boot[arm] = resample(y, score, weights)
        if boot:
            intervals = {}
            for arm, x in boot.items():
                diff = boot["joint"] - x
                valid = diff[np.isfinite(diff)]
                intervals[arm] = {
                    "interval": np.quantile(valid, [0.025, 0.975]).tolist(),
                    "draws": len(valid),
                }
            report["joint_minus"] = intervals
        summary[k] = report
    return summary


def run(bank, seal, grades, grade_seal, dest):
    checked = verify_run(Path.cwd(), bank, seal)
    verified = verify_run(Path.cwd(), grades, grade_seal)
    inputs = [
        *map(Path, checked),
        *map(Path, verified),
        bank / "seal.json",
        grades / "seal.json",
        Path(__file__).relative_to(Path.cwd()),
        Path("scripts/revision_bank.py"),
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "report.json"],
        settings={"bank": seal, "grades": grade_seal, "draws": 20000, "seed": 6251},
    )
    source = json.loads((grades / "report.json").read_text())
    performance = analyze(source["clips"], bank, 20000)
    dump(dest / "report.json", performance)
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Ranking", digest)
    for k, item in performance["add"]["ranking"].items():
        print(k, round(item["average_precision"], 5), performance["add"]["joint_minus"][k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--seal", default=BANK_SEAL)
    parser.add_argument("--grades", type=Path, default=DEST)
    parser.add_argument("--grade-seal", default=GRADES)
    parser.add_argument("--dest", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.bank, args.seal, args.grades, args.grade_seal, args.dest)
