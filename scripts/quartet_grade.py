"""Verify the frozen files before reading any reserved score. Score the actual exports."""

import argparse
import json
import zipfile
from collections import defaultdict

import numpy as np

from .quartet_data import GRADING, OUT, TRAINING, archive, digest, dump, items
from .quartet_reference import read
from .quartet_round import ARMS, PRIMARY, STUDY, verify
from .strings_grade import counts, table, xml

METRICS = {
    "written_part": (4, 5, 1, 2),
    "written": (4, 5, 1, 2),
    "attack_part": (4, 5, 2),
    "attack": (4, 5, 2),
    "absolute_part": (0, 1, 2),
    "spelling_part": (4, 5, 1, 2, 3),
}


def references(dev):
    verify(dev)
    rows = items("dev" if dev else "test")
    if not dev:
        GRADING.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive()) as z:
            for r in rows:
                path = GRADING / (r["id"] + ".krn")
                data = z.read("krn/" + path.name)
                if path.exists() and path.read_bytes() != data:
                    raise ValueError(f"Different grade file {path}")
                if not path.exists():
                    path.write_bytes(data)
    return rows


def marks(ref, estimate):
    outcome = {}
    for name, ids in METRICS.items():
        staff = name.endswith("_part")
        outcome[name] = counts(table(ref, ids, staff), table(estimate, ids, staff))
    graces = table(ref, (0, 1, 2, 3), kind="graces")
    guesses = table(estimate, (0, 1, 2, 3), kind="graces")
    outcome["graces"] = counts(graces, guesses)
    target = next(iter(ref.values()))["bars"]
    chosen = next(iter(estimate.values()))["bars"] if estimate else []
    outcome["meter"] = bool(chosen and target[0][0] == chosen[0][0])
    outcome["bar_count"] = len(target) == len(chosen)
    outcome["meter_lengths"] = [(m, l) for m, k, l in target] == [(m, l) for m, k, l in chosen]
    outcome["key"] = bool(chosen and target[0][1] == chosen[0][1])
    outcome["same_grid"] = ref.keys() == estimate.keys() and all(
        ref[k]["bars"] == estimate[k]["bars"] for k in ref
    )
    outcome["every_event"] = (
        outcome["same_grid"]
        and outcome["spelling_part"]["f1"] == 1
        and outcome["graces"]["f1"] == 1
    )
    return outcome


def summarize(rows, method):
    groups = defaultdict(list)
    for row in rows:
        groups[row["work"]].append(row["scores"][method])

    def values(k):
        return {name: np.mean([s[k]["f1"] for s in group]) for name, group in groups.items()}

    result = {}
    for k in (*METRICS, "graces"):
        per = values(k)
        stats = {
            c: sum(row["scores"][method][k][c] for row in rows)
            for c in ("correct", "predicted", "expected")
        }
        stats.update(
            pooled=2 * stats["correct"] / max(1, stats["predicted"] + stats["expected"]),
            by_work=per,
            macro=np.mean(list(per.values())),
        )
        result[k] = stats
    for k in ("meter", "key", "bar_count", "meter_lengths", "same_grid", "every_event"):
        result[k] = sum(row["scores"][method][k] for row in rows)
    result["failed"] = [r["id"] for r in rows if "failure" in r["scores"][method]]
    return result


def compare(summary, control):
    a = summary[PRIMARY]["written_part"]["by_work"]
    b = summary[control]["written_part"]["by_work"]
    changes = np.array([v - b[k] for k, v in sorted(a.items())])
    draws = np.random.default_rng(6251).choice(changes, (20000, len(changes))).mean(axis=1)
    return {
        "delta": changes.mean(),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "wins": int(sum(changes > 0)),
        "ties": int(sum(changes == 0)),
        "losses": int(sum(changes < 0)),
        "min_leave_one_out": float((changes.sum() - changes.max()) / max(1, len(changes) - 1)),
    }


def aggregate(rows):
    report = {method: summarize(rows, method) for method in ARMS}
    return {
        "clips": len(rows),
        "methods": report,
        "linked_minus": {m: compare(report, m) for m in ARMS if m != PRIMARY},
    }


def grade(dev):
    out = STUDY if dev else OUT
    rows = []
    unique = {}
    for r in references(dev):
        file = (TRAINING if dev else GRADING) / (r["id"] + ".krn")
        truth = read(file)
        scores = {}
        for arm in ARMS:
            dest = out / "predictions" / r["sha256"] / arm
            record = json.loads((dest / "run.json").read_text())
            estimate = {} if "failure" in record else xml(dest / "score.musicxml")
            result = marks(truth, estimate)
            if "failure" in record:
                result["failure"] = record["failure"]
                if result["written_part"]["f1"]:
                    raise ValueError("A missing prediction must score zero")
            scores[arm] = result
        row = {**r, "reference": digest(file), "scores": scores}
        rows.append(row)
        unique.setdefault(r["sha256"], row)
    result = {
        "seal": digest(out / "seal.json"),
        "clips": rows,
        "all": aggregate(rows),
        "deduplicated": aggregate(list(unique.values())),
    }
    dump(out / "results.json", result)
    print("Results", digest(out / "results.json"))
    for arm, report in result["all"]["methods"].items():
        print(
            arm, report["written_part"], "grid", report["meter_lengths"], "failed", report["failed"]
        )
    print(result["all"]["linked_minus"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    grade(parser.parse_args().dev)
