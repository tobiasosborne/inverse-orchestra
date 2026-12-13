"""One-to-one low-string and complete-ensemble grading after a verified seal."""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import file_manifest, file_sha256
from experiments.provenance.history import verify_history
from orchestra.corpus import ANNOTATIONS, SPLIT, reference
from orchestra.grade import counts, summarize
from orchestra.parts import PERC
from symphony.score import PPQ

from .beethoven_grade import load_reference, read_musicxml, reference_path
from .duet_data import dump
from .duet_metrics import pair
from .external_duet_grade import paired
from .foundation_predict import ARMS, LOW
from .sections_audio import bsed

PARTS = {"cello": (10,), "bass": (11,), "low": LOW, "all": None}
METRICS = {
    "section100": {},
    "section50": {"tol": 0.05},
    "pitch100": {"section": False},
    "pitch50": {"section": False, "tol": 0.05},
    "release100": {"offset": True},
}
PRIMARY = "low_section100"


def octaves(path):
    """Use training passages alone to check the annotation pitch convention."""
    piece = int(path.name[5:7])
    if piece not in SPLIT["train"]:
        raise ValueError("The octave audit is restricted to training")
    ref, rows = reference(path)
    literal = read_musicxml(reference_path(piece))
    sounding = load_reference(piece)
    signature = {m.meter for m in sounding.measures}
    if len(signature) != 1:
        raise ValueError("Audit assumes one signature")
    n, d = signature.pop()
    full = 4 * PPQ * n / d
    first = math.floor(min(float(r["start_meas"]) for r in rows))
    aligned = Counter(
        (round((float(row["start_meas"]) - first) * full), int(a[2]))
        for a, row in zip(ref, rows, strict=True)
        if a[3] == 11
    )

    def events(score, shift):
        return Counter(
            (round(note.bar * full + note.position * PPQ), int(note.pitch) + shift)
            for note in score.notes
            if note.section == 11
        )

    written = events(literal, 0)
    actual = events(sounding, 0)
    return {
        "csv": aligned.total(),
        "xml": actual.total(),
        "literal": (aligned & written).total(),
        "sounding": (aligned & actual).total(),
        "shifted": (aligned & events(literal, -12)).total(),
        "trilled": sum(
            r["expression"] == "trill" and a[3] == 11 for a, r in zip(ref, rows, strict=True)
        ),
        "reference": file_sha256(reference_path(piece)),
    }


def metrics(ref, observations):
    scores = {}
    for group, parts in PARTS.items():

        def select(notes, parts=parts):
            return notes if parts is None else notes[np.isin(notes[:, 3], parts)]

        target, heard = select(ref), select(observations)
        for key, options in METRICS.items():
            scores[f"{group}_{key}"] = counts(target, heard, **options)
    return scores


def matches(ref, est):
    """Break ties by total onset displacement to track individual gains and losses."""
    i, j = pair(ref, est, player=True, tol=0.1).T
    return dict(zip(i, j, strict=True))


def audit(ref, baseline, full, record):
    old = matches(ref, baseline)
    new = matches(ref, full)
    kept = [tuple(row) for i, row in enumerate(baseline) if i not in set(record["removed"])]

    def key(a):
        return a[0], int(a[2]), int(a[3])

    source = {(e["start"], e["pitch"], e["section"]): e["origin"] for e in record["added"]}
    added = Counter(map(tuple, full)) - Counter(kept)
    if (
        Counter(kept) + added != Counter(map(tuple, full))
        or Counter(key(a) for a in added.elements()) != Counter(source.keys())
        or any(baseline[i, 3] not in LOW for i in record["removed"])
    ):
        raise ValueError("Recorded edits do not reproduce the revised attacks")
    details = {}
    for name, k in (("cello", 10), ("bass", 11)):
        ids = np.flatnonzero(ref[:, 3] == k)
        gained = set(ids) & (new.keys() - old.keys())
        lost = set(ids) & (old.keys() - new.keys())
        origins = Counter(source.get(key(full[new[i]]), "retained") for i in gained)
        edits = Counter(e["origin"] for e in record["added"] if e["section"] == k)
        counts = Counter(
            gained=len(gained),
            lost=len(lost),
            removed=sum(baseline[i, 3] == k for i in record["removed"]),
        )
        counts.update({"added_" + k: v for k, v in edits.items()})
        counts.update({"recovered_" + k: v for k, v in origins.items()})
        other = ref[ref[:, 3] == 21 - k]
        for offset, label in ((12 if k == 11 else -12, "octave"), (0, "unison")):
            pairs = pair(ref[ids], other - [0, 0, offset, 0], player=False, tol=0.1)
            subset = ids[pairs[:, 0]]
            counts.update(
                {
                    label: len(subset),
                    label + "_before": sum(i in old for i in subset),
                    label + "_after": sum(i in new for i in subset),
                }
            )
        # Short reference contacts and notes doubled by a coincident non-string.
        overlap = ref[np.isin(ref[:, 3], (0, 1, 2, 3, 7))]
        doubled = pair(ref[ids], overlap, player=False, tol=0.1)
        for label, subset in (
            ("short", ids[ref[ids, 1] - ref[ids, 0] <= 0.2 + 1e-8]),
            ("wind_timpani", ids[doubled[:, 0]]),
        ):
            counts.update(
                {
                    label: len(subset),
                    label + "_before": sum(i in old for i in subset),
                    label + "_after": sum(i in new for i in subset),
                }
            )
        details[name] = dict(counts)
    return details


def measure(job):
    path, folder = job
    key = file_sha256(path)
    ref, _ = reference(path)
    report = json.loads((folder / (key + ".json")).read_text())["full"]
    with np.load(folder / (key + ".npz"), allow_pickle=False) as archive:
        if set(archive.files) != set(ARMS):
            raise ValueError("Missing or unexpected arm")
        arrays = {name: archive[name] for name in ARMS}

    def unchanged(a):
        return Counter(map(tuple, a[~np.isin(a[:, 3], LOW)]))

    locked = unchanged(arrays["joint"])
    if any(unchanged(a) != locked for a in arrays.values()):
        raise ValueError("Different non-target attacks")
    edits = audit(ref, arrays["joint"], arrays["full"], report)
    grades = {name: metrics(ref, a[a[:, 3] != PERC]) for name, a in arrays.items()}
    for group in ("cello", "bass"):
        key100 = group + "_section100"
        if (
            grades["full"][key100][0] - grades["joint"][key100][0]
            != edits[group]["gained"] - edits[group]["lost"]
        ):
            raise ValueError("Assignment and maximum-cardinality counts disagree")
    return {
        "id": int(path.name[5:7]),
        "work": path.stem.split("_")[3].split("-")[0],
        "audio": key,
        "take": int(path.name[8]),
        "timing": file_sha256(ANNOTATIONS / (path.stem + ".csv")),
        "grades": {name: {k: z.tolist() for k, z in arm.items()} for name, arm in grades.items()},
        "edits": edits,
    }


def aggregate(rows):
    def pool(subset, arm):
        return {
            key: summarize(np.sum([row["grades"][arm][key] for row in subset], axis=0))
            for key in rows[0]["grades"][arm]
        }

    groups = {}
    for field in ("work", "id"):
        groups[field] = {
            str(k): {a: pool([r for r in rows if r[field] == k], a) for a in ARMS}
            for k in sorted({r[field] for r in rows})
        }
    pooled = {a: pool(rows, a) for a in ARMS}

    def by_work(arm, key):
        return {k: z[arm][key]["f1"] for k, z in groups["work"].items()}

    balanced = {
        a: {key: np.mean(list(by_work(a, key).values())) for key in pooled[a]} for a in ARMS
    }
    details = {}
    for group in ("cello", "bass"):
        total = Counter()
        for row in rows:
            total.update(row["edits"][group])
        details[group] = dict(total)
    return {
        "pooled": pooled,
        "balanced_f1": balanced,
        "edits": details,
        "paired": paired(by_work("full", PRIMARY), by_work("joint", PRIMARY)),
        **groups,
    }


def grade(root, seal, out, workers):
    verify_history(Path.cwd(), root, seal)
    paths = bsed()
    checks = {
        p.name[5:7]: octaves(p)
        for p in paths
        if int(p.name[5:7]) in SPLIT["train"] and p.name[8] == "1"
    }
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(measure, [(p, root / "predictions") for p in paths]))
    verify_history(Path.cwd(), root, seal)
    report = {
        "status": "development",
        "prediction_seal": seal,
        "rows": rows,
        "octaves": checks,
        "graders": file_manifest(
            Path.cwd(),
            [
                Path(__file__),
                Path("scripts/beethoven_grade.py"),
                Path("scripts/duet_metrics.py"),
                Path("scripts/external_duet_grade.py"),
                Path("orchestra/corpus.py"),
                Path("orchestra/grade.py"),
            ],
        ),
    }
    for split, ids in SPLIT.items():
        active = [r for r in rows if r["id"] in ids]
        result = aggregate(active)
        report[split] = result
        print(split, "cello bass low ensemble pitch low50 release matched/predicted/reference")
        for arm in ARMS:
            m = result["pooled"][arm]
            print(
                arm,
                *(
                    round(m[key]["f1"] * 100, 3)
                    for key in (
                        "cello_section100",
                        "bass_section100",
                        PRIMARY,
                        "all_section100",
                        "all_pitch100",
                        "low_section50",
                        "low_release100",
                    )
                ),
                *(m[PRIMARY][f] for f in ("correct", "predicted", "reference")),
                flush=True,
            )
    if out.exists():
        if json.loads(out.read_text()) != report:
            raise ValueError("Preserve earlier grade")
    else:
        dump(out, report)
    print("Grade", file_sha256(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    grade(args.root, args.seal, args.out, args.workers)
