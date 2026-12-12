"""Grade saved oboe note decisions. Never pass labels to the detector."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.adaptation import digest, dump
from experiments.layers import METHODS
from orchestra.grade import counts, summarize

from .layers import OUT
from .oboe import JAN, ROOT, SONGS

CASES = ("original", "matched", "mismatched")


def verify(out):
    seal = json.loads((out / "seal.json").read_text())
    if seal["model"] != digest(ROOT / "player.npz") or any(
        digest(Path(f)) != h for f, h in seal["code"].items()
    ):
        raise ValueError("Model or proposal code changed")
    if set(seal["files"]) != {f"{i}.json" for i in range(9)}:
        raise ValueError("Incomplete panel")
    songs = {}
    for f, h in seal["files"].items():
        if digest(out / f) != h:
            raise ValueError("Prediction changed")
        record = json.loads((out / f).read_text())
        name = record["song"]
        if (
            name in songs
            or name == JAN
            or digest(SONGS / name / "tracks_normalized/01_ob.wav") != record["audio"]
        ):
            raise ValueError("Changed or repeated audio")
        songs[name] = record["predictions"]
    return songs


def reference(name):
    with (SONGS / name / "annotations/01_ob_notes.csv").open() as f:
        rows = []
        for r in csv.DictReader(f):
            a = float(r["TIME"])
            p = round(69 + 12 * np.log2(float(r["VALUE"]) / 440))
            rows.append((a, a + float(r["DURATION"]), p))
    return np.array(rows)


def review_counts(records, truth):
    result = Counter()
    for item in records:
        choice = "blocked" if item["vetoes"] else "accepted"
        result[choice] += 1
        for reason in item["vetoes"]:
            result["veto_" + reason] += 1
        t = item["frame"] * 0.01
        # Grade disputed frames only on unambiguous interiors. This diagnostic
        # counts frames, whereas onset F1 below counts whole note events.
        interior = truth[(truth[:, 0] + 0.05 <= t) & (t < truth[:, 1] - 0.05)]
        if len(interior) != 1:
            result[choice + "_ungraded"] += 1
        elif interior[0, 2] == item["proposal"]:
            result[choice + "_helpful"] += 1
        elif interior[0, 2] == item["before"]:
            result[choice + "_harmful"] += 1
        else:
            result[choice + "_both_wrong"] += 1
    return result


def compare(events, truth, known):
    events = np.asarray(events).reshape(-1, 3)
    new = truth[~np.isin(truth[:, 2], known)]
    return {
        "onset": counts(truth, events, section=False).tolist(),
        "release": counts(truth, events, section=False, offset=True).tolist(),
        "unseen": counts(new, events[~np.isin(events[:, 2], known)], section=False).tolist(),
    }


def grade(out):
    songs = verify(out)
    known = reference(JAN)[:, 2]
    result = {"seal": digest(out / "seal.json")}
    for case in CASES:
        works = {}
        total = Counter()
        for name, est in songs.items():
            ref = reference(name)
            decisions = est[case]
            tally = review_counts(decisions["review"], ref)
            total.update(tally)
            works[name] = {
                method: compare(decisions["notes"][method], ref, known) for method in METHODS
            }
            works[name]["edits"] = dict(tally)
        summary = {}
        for method in METHODS:
            summary[method] = {
                k: summarize(np.sum([v[method][k] for v in works.values()], axis=0))
                for k in ("onset", "release", "unseen")
            }
        result[case] = {"edits": dict(total), "summary": summary, "works": works}
        print(case, dict(total))
        for method, v in summary.items():
            print(
                method,
                v["onset"]["correct"],
                v["onset"]["predicted"],
                *[round(v[k]["f1"], 4) for k in ("onset", "release")],
                v["unseen"]["correct"],
            )
    dump(out / "results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    grade(parser.parse_args().out)
