"""Re-read sealed symphonic editions, then grade them under both Beethoven definitions."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from orchestra.corpus import ANNOTATIONS
from orchestra.grade import counts, describe_reference, summarize
from orchestra.parts import PERC
from symphony.score import Score
from symphony.transcribe import ARMS

from .beethoven_grade import (
    WrittenScore,
    grade_written,
    load_reference,
    read_musicxml,
    reference_path,
    tally,
)
from .duet_data import dump, sha
from .external_duet_grade import paired
from .sections_audio import bsed
from .symphony_round import verify

HISTORICAL = Path("benchmarks/symphony-first-seals.json")
ROOT = Path("outputs/symphony/beethoven-first")
METRICS = (
    "pitch",
    "attack",
    "release",
    "historical",
    "bar_grid",
    "written_onset",
    "section_local",
    "section_absolute",
    "desk_absolute",
    "multi_desk_absolute",
)


def rendered(score):
    """Match the historical scoring rule, retaining the actual signature."""
    pitches = []
    for n, event in score.rows():
        if event.part == PERC:
            continue
        bar, tick = score.locate(n.start)
        m = score.bars[bar]
        offset = (tick + (m.full - (m.stop - m.start) if bar == 0 else 0)) / m.full
        pitches.append(
            (
                score.time(n.start),
                score.time(n.stop),
                event.pitch,
                event.part,
                offset,
                m.numerator * 100 + m.denominator,
                (n.stop - n.start) / m.full,
            )
        )
    return np.array(pitches).reshape(-1, 7)


def onsets(written):
    return Counter((n.pitch, n.section, n.meter, n.bar, n.position) for n in written.notes)


def measure(dest, ref, aligned):
    attempt = json.loads((dest / "attempt.json").read_text())
    if "failure" in attempt:
        heard = np.empty((0, 4))
        playback = np.empty((0, 7))
        predicted = WrittenScore((), (), {}, {}, {})
    else:
        score = Score.load(dest / "ledger.json")
        heard = np.asarray(
            [(e.start, e.end, e.pitch, e.part) for e in score.attacks if e.part != PERC]
        ).reshape(-1, 4)
        playback = rendered(score)
        roster = {c.code: (c.section, c.desk) for c in score.chairs}
        predicted = read_musicxml(dest / "concert.musicxml", roster)
        if len(predicted.notes) != len(playback):
            raise ValueError(f"Different counts for MusicXML and score ledger in {dest}")
    result = grade_written(predicted, ref)
    a, b = onsets(predicted), onsets(ref)
    return {
        "pitch": summarize(counts(aligned, heard, section=False)),
        "attack": summarize(counts(aligned, heard)),
        "release": summarize(counts(aligned, heard, offset=True)),
        "historical": summarize(counts(aligned, playback, written=True)),
        "written_onset": tally((a & b).total(), a.total(), b.total()),
        **{
            k: result[k]
            for k in (
                "bar_grid",
                "section_local",
                "section_absolute",
                "desk_absolute",
                "multi_desk_absolute",
            )
        },
        "failure": attempt.get("failure"),
    }


def job(item):
    path, key, folder = item
    excerpt = int(path.name[5:7])
    truth = load_reference(excerpt)
    aligned = describe_reference(path)
    return {
        "audio": key,
        "id": excerpt,
        "take": int(path.name[8]),
        "reference": sha(reference_path(excerpt)),
        "timing": sha(ANNOTATIONS / (path.stem + ".csv")),
        "scores": {name: measure(folder / key / name, truth, aligned) for name in ARMS},
    }


def aggregate(entries, method, metric):
    groups = sorted({r["id"] for r in entries})

    def pool(rows):
        totals = [
            sum(r["scores"][method][metric][field] for r in rows)
            for field in ("correct", "predicted", "reference")
        ]
        return tally(*totals)

    pieces = {str(k): pool([r for r in entries if r["id"] == k])["f1"] for k in groups}
    return {
        "pooled": pool(entries),
        "by_passage": pieces,
        "mean": float(np.mean([r["scores"][method][metric]["f1"] for r in entries])),
        "mean_pooled_passage": float(np.mean(list(pieces.values()))),
    }


def grade(root, seal):
    keys = verify(root, seal, archived=True)
    jobs = [(path, sha(path), root / "predictions") for path in bsed()]
    if sorted(key for p, key, dest in jobs) != keys:
        raise ValueError("The Beethoven panel is incomplete")
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(job, jobs))
    if keys != verify(root, seal, archived=True):
        raise ValueError("The input changed")
    result = {
        "seal": seal,
        "status": "development",
        "entries": rows,
        "sources": {
            str(p): sha(p)
            for p in (
                Path("scripts/symphony_beethoven.py"),
                Path("scripts/beethoven_grade.py"),
                Path("orchestra/grade.py"),
            )
        },
    }
    for name, ids in [("train", range(1, 11)), ("dev", range(11, 13)), ("test", range(13, 21))]:
        active = [r for r in rows if r["id"] in ids]
        report = {arm: {k: aggregate(active, arm, k) for k in METRICS} for arm in ARMS}
        for arm in ARMS:
            print(
                name,
                arm,
                *(round(report[arm][k]["pooled"]["f1"] * 100, 3) for k in METRICS),
                flush=True,
            )
        report["paired"] = {
            k: paired(report["joint"][k]["by_passage"], report["single"][k]["by_passage"])
            for k in METRICS
        }
        result[name] = report
    dest = root / "scores.json"
    if dest.exists():
        previous = json.loads(dest.read_text())
        previous.pop("sources")
        current = json.loads(json.dumps(result, default=lambda v: v.item()))
        current.pop("sources")
        if previous != current:
            raise ValueError("Changed results")
        print("Reproduced recorded counts and references with current grader", sha(Path(__file__)))
    else:
        dump(dest, result)
    print("Scores", sha(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--seal")
    args = p.parse_args()
    grade(
        args.root,
        args.seal or json.loads(HISTORICAL.read_text())["batches"]["beethoven-first"]["seal"],
    )
