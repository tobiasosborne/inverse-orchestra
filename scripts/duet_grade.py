"""Release KRAISLER references after verifying acoustic and written predictions."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .duet_data import DEV, GRADING, ROOMS, directory, dump, member, rows, sha, split
from .duet_metrics import evaluate
from .duet_reference import reference
from .duet_round import METHODS, folder
from .duet_score import check
from .duet_written import click_f1, written

PERFORMANCE = ("player", "pitch", "piano", "violin", "strict", "release")
SYMBOLIC = ("onset", "written", "hands", "spelling", "piano", "violin")


def release():
    check("test")
    index = directory()
    tasks = []
    for i in range(1, 21):
        if split(i) != "test":
            continue
        key = f"{i:02d}"
        for rel in (
            f"annotation_csv/{key}_notes_VN.csv",
            f"performance_midi/{key}_PF.mid",
            f"score_musicxml/{key}.musicxml",
            f"annotation_csv/{key}_beats.csv",
        ):
            tasks.append((index["KRAISLER/" + rel], GRADING / Path(rel).name))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda p: member(*p), tasks))


def per_clip(role, r):
    ref = DEV if role == "dev" else GRADING
    key = r["id"]
    root = folder(role)
    truth = reference(ref, key)
    with np.load(root / "predictions" / (r["sha256"] + ".npz")) as f:
        performance = {m: evaluate(truth, f[m]) for m in METHODS}
        failure = str(f["failed"]) if "failed" in f else None
    score = root / "notation" / r["sha256"]
    ledger = json.loads((score / "ledger.json").read_text())
    with (ref / (key + "_beats.csv")).open(encoding="utf-8-sig") as f:
        clicks = list(csv.DictReader(f))
    beats = [float(v["beat_time"]) for v in clicks]
    down = [float(v["beat_time"]) for v in clicks if v["beat_type"] == "db"]
    if "failure" not in ledger:
        notation = written(ref / (key + ".musicxml"), score / "score.musicxml")
    else:
        notation = {k: {"f1": 0.0} for k in SYMBOLIC}
        notation.update(failure=ledger["failure"], meter=False, grid=False)
    notation.update(
        beat=click_f1(beats, ledger.get("beats", [])),
        down=click_f1(down, ledger.get("downbeats", [])),
    )
    return {
        **r,
        "performance": performance,
        "notation": notation,
        "failure": failure,
        "zero_lengths": int(sum(truth[:, 1] <= truth[:, 0])),
    }


def average(table):
    pieces = {}
    for key in sorted({v["id"] for v in table}):
        rows = [v for v in table if v["id"] == key]
        pieces[key] = np.mean([v["value"] for v in rows])
    return {"by_piece": pieces, "mean": float(np.mean(list(pieces.values())))}


def aggregate(entries):
    report = {}
    for name in METHODS:
        results = report[name] = {}
        for score in PERFORMANCE:
            results[score] = average(
                [{"id": e["id"], "value": e["performance"][name][score]["f1"]} for e in entries]
            )
        results["unisons"] = {
            k: sum(e["performance"][name]["unisons"][k] for e in entries)
            for k in ("correct", "reference")
        }
    report["notation"] = {
        k: average([{"id": e["id"], "value": e["notation"][k]["f1"]} for e in entries])
        for k in (*SYMBOLIC, "beat", "down")
    }
    report["notation"].update(
        {k: sum(e["notation"][k] for e in entries) for k in ("meter", "grid")}
    )
    return report


def paired(result, name):
    a = result["fusion"]["player"]["by_piece"]
    b = result[name]["player"]["by_piece"]
    changes = np.array([a[k] - b[k] for k in sorted(a)])
    draws = np.random.default_rng(6251).choice(changes, (20000, len(changes))).mean(axis=1)
    return {
        "delta": changes.mean(),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "wins": int(sum(changes > 0)),
        "ties": int(sum(changes == 0)),
        "losses": int(sum(changes < 0)),
    }


def grade(role):
    if role == "test":
        release()
    else:
        check(role)
    entries = [per_clip(role, r) for r in rows(role)]
    out = folder(role)
    result = aggregate(entries)
    conditions = {room: aggregate([e for e in entries if e["room"] == room]) for room in ROOMS}
    comparison = {m: paired(result, m) for m in METHODS if m != "fusion"}
    report = {
        "attacks": sha(out / "seal.json"),
        "written": sha(out / "written.json"),
        "entries": entries,
        "overall": result,
        "rooms": conditions,
        "paired": comparison,
    }
    dump(out / "results.json", report)
    for method in METHODS:
        print(
            method,
            *[round(result[method][k]["mean"] * 100, 3) for k in PERFORMANCE],
            result[method]["unisons"],
        )
    print(
        "notation",
        *[round(result["notation"][k]["mean"] * 100, 3) for k in (*SYMBOLIC, "beat", "down")],
    )
    print("paired", comparison)
    print("results", sha(out / "results.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true")
    grade("dev" if parser.parse_args().dev else "test")
