"""Precision, fixed-voice ranges and a suppression-aware ceiling for sealed predictions."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from experiments.section_headroom.audit import ARMS, actual, interval
from experiments.section_headroom.matching import coincidences, match, neighbors
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.parts import NTRAIN, PARTS

from .duet_data import dump
from .section_headroom_grade import OUTPUT, PREDICTED, collapse
from .section_headroom_predict import DEST
from .sections_audio import bsed

GRADE = "3d0dc1999d3c85a179e9ba550c93788909a8709639c3d2a8d749b1de44bd6c1c"
OUT = Path("outputs/section-headroom/limits")


def spaced(times, candidates, gap=0.067, tol=0.10):
    """Match within one pitch and one section, protecting the minimum spacing.

    Crossing pairs can be uncrossed at the same constant tolerance. For each
    candidate either skip it or match a legal label after a disjoint prefix.
    Prefix maxima also account for skipping any number of labels.
    """
    t = np.sort(np.asarray(times, float))
    x = np.sort(np.asarray(candidates, float))
    if gap < 0 or tol < 0:
        raise ValueError("Invalid temporal limits")
    best = np.zeros((len(x) + 1, len(t) + 1), int)
    for i, a in enumerate(x):
        before = np.count_nonzero(a - x[:i] >= gap)
        paired = np.where(abs(t - a) <= tol + 1e-8, 1 + best[before, :-1], 0)
        best[i + 1, 1:] = np.maximum.accumulate(np.maximum(best[i, 1:], paired))
    return int(best[-1, -1])


def caps(parts, adj, ranges, quota, subset, expected):
    """Achievable extrema per subset among globally maximal assignments."""
    values = []
    for group in (subset, ~subset):
        hits = match(parts, adj, ranges, quota, order=np.argsort(group, kind="stable"))
        if int(sum(hits >= 0)) != expected:
            raise ValueError("Inconsistent global capacity")
        values.append(int(sum(hits[subset] >= 0)))
    return values


def analyze(job):
    wav, file, computed = job
    ref = reference(wav)[0]
    with np.load(file, allow_pickle=False) as data:
        meta = data["meta"]
        estimates = {k: data[k] for k in ARMS}
        scores = {k: data[k + "_scores"] for k in ARMS}
    parts = ref[:, 3].astype(int)
    adj = neighbors(ref, meta[:, 0], meta[:, 2])
    ranges = np.column_stack(
        [(meta[:, 2] >= v.low) & (meta[:, 2] <= v.high) for v in PARTS[:NTRAIN]]
    )
    constraints = {"pool": ranges, **{k: ranges & (scores[k] >= 0.25) for k in ARMS}}
    tight = {k: np.zeros(NTRAIN, int) for k in constraints}
    for sec in np.unique(parts):
        for pitch in np.unique(ref[parts == sec, 2]):
            t = ref[(parts == sec) & (ref[:, 2] == pitch), 0]
            cand = meta[:, 2] == pitch
            for name, allowed in constraints.items():
                onsets = meta[cand & allowed[:, sec], 0]
                z = spaced(t, onsets)
                if z > spaced(t, onsets, gap=0.0):
                    raise ValueError("Suppression added hits")
                tight[name][sec] += z
    totals = computed["by_section"]
    for k in ARMS:
        if np.any(tight[k] < totals[k]) or np.any(tight[k] > totals[k + "_cut25"]):
            raise ValueError("Score and suppression ceilings are inconsistent")
    if np.any(tight["pool"] > totals["legal"]):
        raise ValueError("Spacing increased the pool")
    # These collision deficits are lower bounds: one group may compete with another.
    duplicated = Counter((p, s, t) for t, _, p, s in ref)
    exact = np.zeros(NTRAIN, int)
    for (p, s, t), n in duplicated.items():
        local = int(sum((meta[:, 2] == p) & (abs(meta[:, 0] - t) <= 0.10000001)))
        if local:
            exact[int(s)] += max(0, n - local)
    section_masks = {p.name: parts == k for k, p in enumerate(PARTS[:NTRAIN])}
    families = np.array([PARTS[k].family for k in parts])
    groups = {**section_masks, **{k: families == k for k in sorted(set(families))}}
    cross = coincidences(ref) >= 2
    result = {"spaced": {k: x.tolist() for k, x in tight.items()}, "duplicates": exact.tolist()}
    for k in ARMS:
        pred = estimates[k]
        pred_parts = pred[:, 3].astype(int)
        nearby = neighbors(pred, ref[:, 0], ref[:, 2])
        correct_part = np.array(
            [any(parts[j] == s for j in v) for s, v in zip(pred_parts, nearby, strict=True)]
        )
        any_pitch = np.array(list(map(bool, nearby)))
        precision = {}
        for i, p in enumerate(PARTS):
            region = pred_parts == i
            aligned = int(sum(region & correct_part))
            correct = totals[k][i] if i < NTRAIN else 0
            precision[p.name] = [
                int(region.sum()),
                correct,
                aligned - correct,
                int(sum(region & any_pitch & ~correct_part)),
                int(sum(region & ~any_pitch)),
            ]
            if min(precision[p.name]) < 0 or sum(precision[p.name][1:]) != region.sum():
                raise ValueError("Prediction categories must partition the events")
        old = actual(meta, pred)
        quota = old.sum(1)
        fixed = computed["fixed_slots"][k]
        bounds = {}
        shared = {}
        for name, group in groups.items():
            bounds[name] = caps(parts, adj, ranges, quota, group, fixed) if group.any() else [0, 0]
            doubled = group & cross
            row = {"count": int(doubled.sum())}
            for label, valid, number in (
                ("hits", old, k),
                ("active", ranges & (quota[:, None] > 0), k + "_active"),
                ("pool", ranges, "pool"),
            ):
                row[label] = (
                    interval(parts, adj, valid, doubled, sum(totals[number]))
                    if doubled.any()
                    else [0, 0]
                )
            shared[name] = row
        result[k] = {"precision": precision, "ranges": bounds, "cross": shared}
    return result


def aggregate(rows):
    result = {
        "spaced": collapse([r["spaced"] for r in rows]),
        "duplicates": np.sum([r["duplicates"] for r in rows], axis=0).tolist(),
    }
    for arm in ARMS:
        result[arm] = {}
        for key in ("precision", "ranges"):
            names = {n for r in rows for n in r[arm][key]}
            width = 2 if key == "ranges" else 5
            result[arm][key] = {
                n: np.sum([r[arm][key].get(n, [0] * width) for r in rows], axis=0).tolist()
                for n in names
            }
        groups = {n for r in rows for n in r[arm]["cross"]}
        result[arm]["cross"] = {
            n: collapse([r[arm]["cross"][n] for r in rows if n in r[arm]["cross"]]) for n in groups
        }
    return result


def run(args):
    estimates = verify_run(Path.cwd(), args.tables, args.seal)
    grades = verify_run(Path.cwd(), args.study, args.grade)
    if json.loads((args.study / "freeze.json").read_text())["settings"]["predictions"] != args.seal:
        raise ValueError("Incompatible measurements")
    record = json.loads((args.study / "report.json").read_text())
    keys = json.loads((args.tables / "freeze.json").read_text())["settings"]["keys"]
    waves = bsed()[48:]
    inputs = [
        *map(Path, estimates),
        *map(Path, grades),
        args.tables / "seal.json",
        args.study / "seal.json",
        *(ANNOTATIONS / (p.stem + ".csv") for p in waves),
        *(
            Path(s)
            for s in (
                "scripts/section_headroom_checks.py",
                "scripts/section_headroom_grade.py",
                "scripts/section_headroom_predict.py",
                "scripts/duet_data.py",
                "scripts/sections_audio.py",
                "experiments/section_headroom/matching.py",
                "experiments/section_headroom/audit.py",
                "experiments/provenance/__init__.py",
                "orchestra/corpus.py",
                "orchestra/parts.py",
            )
        ),
    ]
    dest = args.out / "report.json"
    job = begin_run(
        Path.cwd(),
        args.out,
        inputs=inputs,
        outputs=[dest],
        settings={"stage": "secondary analysis", "predictions": args.seal, "grade": args.grade},
    )
    tasks = [
        (wav, args.tables / "tables" / (k + ".npz"), record["recordings"][k])
        for wav, k in zip(waves, keys, strict=True)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(analyze, tasks))
    total = aggregate(rows)
    dump(
        dest,
        {
            "total": total,
            "recordings": dict(zip(keys, rows, strict=True)),
            "excerpts": {str(13 + i): aggregate(rows[4 * i : 4 * i + 4]) for i in range(8)},
        },
    )
    h = job.seal()
    verify_run(Path.cwd(), args.out, h)
    print("Checks", h)
    print("Spaced", {k: sum(v) for k, v in total["spaced"].items()})
    print("Duplicated", sum(total["duplicates"]))
    for k in ARMS:
        print(k, np.sum(list(total[k]["precision"].values()), axis=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables", type=Path, default=DEST)
    p.add_argument("--seal", default=PREDICTED)
    p.add_argument("--study", type=Path, default=OUTPUT)
    p.add_argument("--grade", default=GRADE)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 6))
    run(p.parse_args())
