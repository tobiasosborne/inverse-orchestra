"""Measure off-target changes in the exposed chamber panels after freezing every edition."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from symphony.score import PPQ, Score

from .beethoven_grade import read_musicxml, tally
from .chamber_data import panels
from .duet_data import dump
from .gatescore_grade import compare, truth_live, truth_urmp, written
from .live_acquire import inventory
from .subdivision_predict import MAIN, fixed


def evaluate(job):
    directory, key, item, kind = job
    if kind == "chamber":
        truth, inputs, _ = truth_urmp(*item)
        work = item[1]["work"]
    else:
        truth, inputs, _ = truth_live(item["id"])
        work = item["work"]
    base = Score.load(directory / key / "original/ledger.json")
    results = {}
    for policy in MAIN:
        path = directory / key / policy
        card = json.loads((path / "attempt.json").read_bytes())
        if card["method"] != policy or card["audio"] != key:
            raise ValueError("Wrong method or recording")
        if "failure" in card:
            results[policy] = {
                "failure": card["failure"],
                "metrics": {k: compare([], v) for k, v in truth.items()},
            }
            continue
        score = Score.load(path / "ledger.json")
        fixed(base, score)
        xml = read_musicxml(
            path / "concert.musicxml", {c.code: (c.section, c.desk) for c in score.chairs}
        )
        expected = Counter(
            (a.pitch, a.part, a.chair.desk, n.start, n.stop) for n, a in score.rows()
        )
        parsed = Counter(
            (n.pitch, n.section, n.desk, n.elapsed * PPQ, (n.elapsed + n.duration) * PPQ)
            for n in xml.notes
        )
        if expected != parsed:
            raise ValueError("Tied score events differ from exported version")
        starts = {n.attack: n.start for n in base.notes}
        lengths = {n.attack: n.stop - n.start for n in base.notes}
        results[policy] = {
            "metrics": {name: compare(written(xml, name), ref) for name, ref in truth.items()},
            "moved": sum(n.start != starts[n.attack] for n in score.notes),
            "resized": sum(n.stop - n.start != lengths[n.attack] for n in score.notes),
        }
    return {"recording": key, "sources": inputs, "work": work, "results": results}


def summarize(rows, metric):
    answer = {}
    for policy in MAIN:
        measures = defaultdict(list)
        counts = Counter()
        for row in rows:
            arm = row["results"][policy]
            m = arm["metrics"][metric]
            counts.update(m)
            for name in ("moved", "resized"):
                counts[name] += arm.get(name, 0)
            counts["failures"] += int("failure" in arm)
            measures[row["work"]].append(
                [tally(m[k], m["predicted"], m["reference"])["f1"] for k in ("onsets", "correct")]
            )
        onset, span = np.mean([np.mean(v, axis=0) for v in measures.values()], axis=0)
        answer[policy] = dict(counts) | {"macro_onset": float(onset), "macro_span": float(span)}
        print(
            metric,
            policy,
            counts["moved"],
            counts["resized"],
            counts["onsets"],
            counts["correct"],
            round(100 * onset, 3),
            round(100 * span, 3),
            counts["failures"],
            flush=True,
        )
    return answer


def run(root, seal, out, workers):
    predictions = verify_run(Path.cwd(), root, seal)
    settings = json.loads((root / "freeze.json").read_bytes())["settings"]
    kind = settings["corpus"]
    if kind == "chamber":
        catalogue = {
            r["files"][0]["sha256"]: (role, r) for role, rows in panels().items() for r in rows
        }
    elif kind == "live":
        catalogue = {r["audio"]["sha256"]: r for r in inventory()["recordings"]}
    else:
        raise ValueError("Unknown corpus")
    if set(catalogue) != set(settings["keys"]) or tuple(settings["methods"]) != MAIN:
        raise ValueError("Incomplete panel")
    directory = root / "predictions"
    for key in catalogue:
        for name in MAIN:
            card = directory / key / name / "attempt.json"
            if str(card) not in predictions:
                raise ValueError("Missing sealed attempt")
            if "failure" not in json.loads(card.read_bytes()):
                for blob in ("ledger.json", "concert.musicxml"):
                    if str(card.parent / blob) not in predictions:
                        raise ValueError("Missing sealed edition")
    report = out / "grades.json"
    files = [
        Path("scripts") / (s + ".py")
        for s in (
            "beethoven_grade",
            "chamber_reference",
            "chamber_data",
            "gatescore_grade",
            "duet_data",
            "live_acquire",
            "live_grader",
            "live_midi",
            "subdivision_predict",
        )
    ]
    with ProcessPoolExecutor(workers) as pool:
        # Capture the immutable reference manifest before grading. Reconcile
        # the same hashes with the independently loaded worker inputs below.
        references = {}
        for value in catalogue.values():
            sources = truth_urmp(*value)[1] if kind == "chamber" else truth_live(value["id"])[1]
            references.update(sources)
        frozen = begin_run(
            Path.cwd(),
            out,
            inputs=[
                *predictions,
                root / "seal.json",
                root / "freeze.json",
                Path(__file__),
                *files,
                *references,
                "symphony/score.py",
            ],
            outputs=[report],
            settings={"stage": "development", "forecast": seal, "corpus": kind},
        )
        rows = list(pool.map(evaluate, [(directory, k, v, kind) for k, v in catalogue.items()]))
    if {p: h for row in rows for p, h in row["sources"].items()} != references:
        raise ValueError("Reference inputs changed")
    result = {name: summarize(rows, name) for name in rows[0]["results"]["original"]["metrics"]}
    dump(report, {"summary": result, "rows": rows})
    final = frozen.seal()
    verify_run(Path.cwd(), out, final)
    print("Grade seal", final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    a = p.parse_args()
    run(a.root, a.seal, a.out, a.workers)
