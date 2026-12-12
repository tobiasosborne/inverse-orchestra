"""Re-read sealed MusicXML. Diagnose value errors on identical acoustic matches."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import file_manifest, file_sha256
from experiments.provenance.history import verify_history
from orchestra.corpus import ANNOTATIONS, SPLIT
from orchestra.parts import PERC
from symphony.score import Score
from symphony.transcribe import ARMS

from .beethoven_grade import (
    WrittenNote,
    WrittenScore,
    grade_written,
    load_reference,
    read_musicxml,
    reference_path,
    tally,
)
from .duet_data import dump
from .external_duet_grade import paired
from .quartet_data import GRADING, PANEL, items
from .quartet_reference import read
from .values_labels import measure_labels, pairs, panel
from .values_predict import FIRST, METHODS, QUARTETS, inputs


def quartet(path):
    parts = {"Violin I": (8, 1), "Violin II": (8, 2), "Viola": (9, 1), "Cello": (10, 1)}
    notes = []
    for staff, track in read(path).items():
        for elapsed, duration, pitch, _, bar, pos in track["notes"]:
            meter = tuple(map(int, track["bars"][bar][0].split("/")))
            notes.append(
                WrittenNote(pitch, *parts[staff], bar, meter, pos, duration, elapsed, staff)
            )
    return WrittenScore(tuple(notes), (), parts, {}, {})


def metrics(prediction, truth):
    grade = grade_written(prediction, truth)
    result = {name: grade[name + "_absolute"] for name in ("section", "desk", "multi_desk")}
    if truth.measures:
        result["bars"] = grade["bar_grid"]

    def keys(score, depth, values):
        return Counter(
            (n.pitch, n.bar, n.position, n.meter)
            + (n.section, n.desk)[:depth]
            + ((n.duration,) if values else ())
            for n in score.notes
        )

    for depth, key in enumerate(("pitch", "section", "desk")):
        for values in (True, False) if not depth else (False,):
            a, b = keys(prediction, depth, values), keys(truth, depth, values)
            result[key + ("" if values else "_onset")] = tally(
                (a & b).total(), a.total(), b.total()
            )
    return result


def durations(source, path):
    refs, lengths, scale = measure_labels(path, source)
    groups = {}
    for section, key in ((True, "section"), (False, "pitch")):
        i, j = pairs(source, refs, section)
        groups[key] = ([source.notes[x].attack for x in i], lengths[j])
    return groups, scale


def diagnose(score, groups, scale):
    result = {}
    spans = {n.attack: n.stop - n.start for n in score.notes}
    for key, (ids, lengths) in groups.items():
        predicted = np.array([spans[i] for i in ids])
        for kind, ratio in (("native", 1), ("scaled", scale)):
            correct = int(np.isclose(predicted, lengths * ratio, atol=1e-8, rtol=0).sum())
            # Equal denominators make F1 the conditional accuracy.
            result[key + "_" + kind] = tally(correct, len(ids), len(ids))
    return result


def measure(job):
    root, arm, record = job
    ident, work, key = record["id"], record["work"], record["sha256"]
    folder = root / "predictions" / arm / key
    if arm == "quartet":
        path = GRADING / (ident + ".krn")
        truth = quartet(path)
        sources = [path]
        baseline = folder / "base"
        analysis = None
    else:
        baseline = FIRST / "predictions" / key / arm
        path = record["file"]
        truth = load_reference(ident)
        sources = [reference_path(ident), ANNOTATIONS / (path.stem + ".csv")]
        analysis = durations(Score.load(baseline / "ledger.json"), path)
    origin = Score.load(baseline / "ledger.json")
    starts = {n.attack: n.start for n in origin.notes}
    scores = {}
    diagnostics = {}
    paths = {"base": baseline, **{name: folder / name for name in METHODS[arm]}}
    for name, dest in paths.items():
        score = Score.load(dest / "ledger.json")
        current = {n.attack: n.start for n in score.notes}
        if (
            score.bars != origin.bars
            or score.clock != origin.clock
            or score.attacks != origin.attacks
            or current.keys() != starts.keys()
        ):
            raise ValueError(f"Different attack identities, desks or clock in {dest}")
        if name in {"duration", "next", "release"} and current != starts:
            raise ValueError("Unexpected onset movement")
        written = read_musicxml(
            dest / "concert.musicxml", {c.code: (c.section, c.desk) for c in score.chairs}
        )
        if len(written.notes) != sum(a.part != PERC for _, a in score.rows()):
            raise ValueError("Unexpected MusicXML event count")
        scores[name] = metrics(written, truth)
        if analysis:
            scores[name].update(diagnose(score, *analysis))
        diagnostics[name] = {
            "moved": sum(current[k] != v for k, v in starts.items()),
            "extra_voice_notes": sum(n.voice > 1 for n in score.notes),
            "joined_ties": written.diagnostics.get("joined_ties", 0),
            "outside_100ms": len(score.alignment()["outside"]),
        }
    return {
        "id": ident,
        "work": work,
        "key": key,
        "sources": file_manifest(Path.cwd(), sources),
        "scores": scores,
        "diagnostics": diagnostics,
        "scale": analysis[1] if analysis else None,
    }


def aggregate(rows):
    methods = rows[0]["scores"]

    def pool(method, key, entries):
        return tally(
            *(
                sum(r["scores"][method][key][field] for r in entries)
                for field in ("correct", "predicted", "reference")
            )
        )

    out = {m: {k: pool(m, k, rows) for k in methods[m]} for m in methods}

    def changes(method, key, group):
        values = {}
        for name in sorted({r[group] for r in rows}):
            values[str(name)] = pool(method, key, [r for r in rows if r[group] == name])["f1"]
        return values

    out["by_passage"] = {m: changes(m, "desk", "id") for m in methods}
    out["paired"] = {
        k: paired(changes("full", k, "work"), changes("base", k, "work")) for k in methods["base"]
    }
    out["diagnostics"] = {
        m: {k: sum(r["diagnostics"][m][k] for r in rows) for k in rows[0]["diagnostics"][m]}
        for m in methods
    }
    for m in methods:
        print(
            m,
            *(
                f"{k}={out[m][k]['correct']}/{out[m][k]['f1'] * 100:.3f}"
                for k in (
                    "desk",
                    "desk_onset",
                    "section",
                    "pitch",
                    "section_native",
                    "section_scaled",
                )
                if k in out[m]
            ),
            flush=True,
        )
    return out


def grade(root, seal, workers):
    verify_history(Path.cwd(), root, seal)
    transfer = json.loads((root / "freeze.json").read_text())["settings"]["quartet"]
    if transfer:
        keys = {h for _, h, _ in inputs(True)}
        records = items("test")
        if (
            file_sha256(PANEL) != json.loads((QUARTETS / "freeze.json").read_text())["panel"]
            or {r["sha256"] for r in records} != keys
        ):
            raise ValueError("Changed quartet panel")
        arms = ["quartet"]
    else:
        records = [
            {
                "id": int(p.name[5:7]),
                "work": p.stem.split("_")[3].split("-")[0],
                "sha256": h,
                "file": p,
            }
            for p, h in panel(range(1, 21))
        ]
        arms = ARMS
    report = {
        "seal": seal,
        "status": "development",
        "graders": file_manifest(
            Path.cwd(),
            [
                Path(__file__),
                Path("scripts/values_labels.py"),
                Path("scripts/beethoven_grade.py"),
                Path("scripts/quartet_reference.py"),
                Path("scripts/external_duet_grade.py"),
                Path("orchestra/corpus.py"),
            ],
        ),
    }
    with ProcessPoolExecutor(workers) as pool:
        for arm in arms:
            rows = list(pool.map(measure, [(root, arm, r) for r in records]))
            report[arm] = {"entries": rows}
            if transfer:
                unique = {r["key"]: r for r in rows}
                report[arm]["all"] = aggregate(rows)
                report[arm]["unique"] = aggregate(list(unique.values()))
            else:
                for split, ids in SPLIT.items():
                    print(arm, split, flush=True)
                    report[arm][split] = aggregate([r for r in rows if r["id"] in ids])
    verify_history(Path.cwd(), root, seal)
    path = root / "scores.json"
    if path.exists():
        if json.loads(path.read_text()) != report:
            raise ValueError("Preserve earlier results")
    else:
        dump(path, report)
    print("Grades", file_sha256(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("seal")
    p.add_argument("--workers", type=int, default=6, choices=range(1, 11))
    args = p.parse_args()
    grade(args.out, args.seal, args.workers)
