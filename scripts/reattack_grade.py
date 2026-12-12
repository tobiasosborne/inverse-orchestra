"""Score frozen boundary predictions on the historical duet development panel."""

import argparse

import numpy as np

from .duet_data import DEV, GRADING, ROOMS, dump, rows, sha
from .duet_grade import average, paired
from .duet_metrics import evaluate, pair, summary
from .duet_reference import reference
from .reattack_round import METHODS, OUT, verify

SCORES = (
    "player",
    "pitch",
    "strict",
    "piano",
    "violin",
    "release",
    "piano_release",
    "violin_release",
)


def repeat_pairs(violin):
    """Same pitch returning within 200 ms of its previous end, including ornaments."""
    last = {}
    pairs = []
    for i, (start, _, pitch, _) in enumerate(violin):
        if pitch in last:
            j = last[pitch]
            if start - violin[j, 0] >= 0.04 and start - violin[j, 1] <= 0.20:
                pairs.append((j, i))
        last[pitch] = i
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def boundaries(ref, est):
    """Track split recall and spurious cuts inside held violin annotations."""
    truth = ref[ref[:, 3] == 1]
    notes = est[est[:, 3] == 1]
    i, j = pair(truth, notes).T
    repeats = repeat_pairs(truth)
    extra = np.delete(notes, j, axis=0)
    a, b, p = truth[:, :3].T
    inside = (
        (extra[:, 0, None] > a + 0.1) & (extra[:, 0, None] < b - 0.05) & (extra[:, 2, None] == p)
    )
    return {
        "repeats": len(repeats),
        "recovered": int(np.isin(repeats, i).all(axis=1).sum()),
        "false_splits": int(inside.any(axis=1).sum()),
    }


def measure(ref, est):
    result = evaluate(ref, est)
    for k, name in enumerate(("piano_release", "violin_release")):
        a = ref[ref[:, 3] == k]
        b = est[est[:, 3] == k]
        result[name] = summary(len(pair(a, b, release=True)), len(b), len(a))
    result["boundaries"] = boundaries(ref, est)
    return result


def aggregate(entries):
    result = {}
    for name in METHODS:
        by_method = result[name] = {}
        for score in SCORES:
            by_method[score] = average(
                [{"id": e["id"], "value": e[name][score]["f1"]} for e in entries]
            )
        for key in ("unisons", "boundaries"):
            by_method[key] = {
                metric: sum(e[name][key][metric] for e in entries)
                for metric in entries[0][name][key]
            }
    return result


def comparisons(result):
    tests = [
        ("events", "fusion"),
        ("events", "timing"),
        ("reattack", "fusion"),
        ("reattack", "mix"),
    ]
    # Reuse the original resampling rules, pairing whole performances.
    return {
        f"{a}-{b}": {
            k: paired(
                {"fusion": {"player": result[a][k]}, "baseline": {"player": result[b][k]}},
                "baseline",
            )
            for k in SCORES
        }
        for a, b in tests
    }


def grade(role):
    verify(role)
    dest = OUT / role
    entries = []
    for r in rows(role):
        truth = reference(DEV if role == "dev" else GRADING, r["id"])
        with np.load(dest / (r["sha256"] + ".npz")) as z:
            entries.append({**r, **{name: measure(truth, z[name]) for name in METHODS}})
    result = aggregate(entries)
    report = {
        "predictions": sha(dest / "seal.json"),
        "entries": entries,
        "overall": result,
        "paired": comparisons(result),
        "rooms": {room: aggregate([e for e in entries if e["room"] == room]) for room in ROOMS},
    }
    dump(dest / "results.json", report)
    for name, v in result.items():
        print(name, *[round(100 * v[k]["mean"], 3) for k in SCORES], v["unisons"], v["boundaries"])
    print("Results", sha(dest / "results.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("dev", "test"))
    grade(parser.parse_args().role)
