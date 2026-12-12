"""Release MusicNet annotations only after the external prediction seal verifies."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .duet_data import dump, sha
from .duet_metrics import evaluate, summary
from .external_duet import METHODS, OUT, ROOT, SECONDS, SR, catalogue, url, verify
from .fetch import download

METRICS = ("player", "pitch", "piano", "violin", "strict", "release")
PROGRAMS = {1: 0, 41: 1}


def window(events):
    data = np.asarray(events, dtype=float).reshape(-1, 4)
    if not np.isfinite(data).all():
        raise ValueError("Invalid event")
    inside = data[(data[:, 0] >= 0) & (data[:, 0] < SECONDS)]
    inside[:, 1] = np.minimum(SECONDS, inside[:, 1])
    return inside


def reference(file):
    events = []
    with file.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            a = int(row["start_time"])
            if 0 <= a < SR * SECONDS:
                b = int(row["end_time"])
                pitch = int(row["note"])
                program = int(row["instrument"])
                if program not in PROGRAMS:
                    raise ValueError(f"Unknown MusicNet instrument {program}")
                events.append((a / SR, b / SR, pitch, PROGRAMS[program]))
    if not events:
        raise ValueError("No reference attacks")
    return window(events)


def average(entries, arm, metric):
    works = defaultdict(lambda: defaultdict(list))
    values = []
    for row in entries:
        scores = row["scores"][arm][metric]
        works[row["work"]][row["movement"]].append(scores["f1"])
        values.append(scores)
    by_work = {
        work: np.mean([np.mean(repeats) for repeats in movements.values()])
        for work, movements in sorted(works.items())
    }
    return {
        "by_work": by_work,
        "mean": np.mean(list(by_work.values())),
        "recording_mean": np.mean([s["f1"] for s in values]),
        "pooled": summary(
            *(sum(s[key] for s in values) for key in ("correct", "estimated", "reference"))
        ),
    }


def aggregate(entries):
    overall = {}
    for arm in METHODS:
        overall[arm] = {m: average(entries, arm, m) for m in METRICS}
        overall[arm]["unisons"] = {
            k: sum(e["scores"][arm]["unisons"][k] for e in entries)
            for k in ("correct", "reference")
        }
    return overall


def paired(a, b):
    """Resample whole works with identical draws for both systems."""
    if a.keys() != b.keys():
        raise ValueError("Mismatched works")
    changes = {k: a[k] - b[k] for k in sorted(a)}
    diff = np.array(list(changes.values()))
    draws = np.random.default_rng(6251).choice(diff, (20000, len(diff))).mean(axis=1)
    return {
        "by_work": changes,
        "delta": diff.mean(),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "wins": int(sum(diff > 0)),
        "ties": int(sum(diff == 0)),
        "losses": int(sum(diff < 0)),
    }


def grade():
    panel = verify()
    meta = catalogue()
    seal = OUT / "seal.json"
    frozen = {"seal": sha(seal), "grader": sha(Path(__file__))}
    lock = ROOT / "grading/lock.json"
    if lock.exists():
        if json.loads(lock.read_text()) != frozen:
            raise ValueError("Seal or grader changed after reference release")
    else:
        dump(lock, frozen)

    def get(item):
        key, record = item
        name = record["id"]
        ref = download(url(name) + ".csv", ROOT / "grading" / (name + ".csv"))
        truth = reference(ref)
        with np.load(OUT / "predictions" / (key + ".npz")) as z:
            scores = {m: evaluate(truth, window(z[m])) for m in METHODS}
        return {
            **meta[name],
            "id": name,
            "audio": key,
            "reference": sha(ref),
            "zero_lengths": int(sum(truth[:, 1] <= truth[:, 0])),
            "scores": scores,
        }

    with ThreadPoolExecutor(4) as pool:
        entries = sorted(pool.map(get, panel.items()), key=lambda e: e["id"])
    if panel != verify() or frozen != {"seal": sha(seal), "grader": sha(Path(__file__))}:
        raise ValueError("Inputs changed during grading")
    overall = aggregate(entries)
    comparison = {
        name: paired(overall["fusion"]["player"]["by_work"], overall[name]["player"]["by_work"])
        for name in METHODS
        if name != "fusion"
    }
    result = {
        **frozen,
        "entries": entries,
        "overall": overall,
        "paired": comparison,
        "failed": json.loads(seal.read_text())["failed"],
    }
    file = OUT / "results.json"
    if file.exists():
        if json.loads(file.read_text()) != result:
            raise ValueError("Results changed since first grading")
    else:
        dump(file, result)
    for name in METHODS:
        print(name, *[round(100 * overall[name][m]["mean"], 3) for m in METRICS])
    print("Paired vs grouped", comparison["grouped"])
    print("Results", sha(file))


if __name__ == "__main__":
    grade()
