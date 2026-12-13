"""Independently grade the locked development edits and counterfactuals."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from symphony.score import Score

from .beethoven_grade import tally
from .chamber_data import DEVELOPMENT, panels, reference_files
from .chamber_metrics import grade_attacks, grade_musicxml
from .chamber_reference import load_reference
from .duet_data import dump
from .revision_bank import BANK, MASKS, load
from .revision_data import CROSSFIT, _attack
from .revision_round import OUT

SEAL = "36cee4b4374cb835947e9ac690e6f596d515df161b44a7220168e27e73262612"
DEST = Path("outputs/revision/grades1")
TIMED = ("pitch50", "pitch100", "section50", "section100", "desk100")
WRITTEN = (
    "elapsed_section_onset",
    "nominal_absolute_section_onset",
    "nominal_absolute_section_span",
    "corroborated_absolute_section_span",
)


def grade_score(source, ref, mid):
    if source:
        score = Score.load(source / "ledger.json")
        mapping = {c.code: (c.section, c.desk) for c in score.chairs}
        xml = grade_musicxml(source / "concert.musicxml", ref, part_map=mapping)
        notes = score.attacks
    else:
        xml = grade_musicxml(None, ref)
        notes = ()
    tail = replace(ref, attacks=tuple(n for n in ref.attacks if n.start >= mid))
    full = grade_attacks(notes, ref)
    late = grade_attacks(tuple(n for n in notes if n.start >= mid), tail)
    result = {k: full[k] for k in TIMED}
    result.update({"late_" + k: late[k] for k in TIMED})
    result.update({k: xml[k] for k in WRITTEN})
    return result


def _match(pred, times):
    p = sorted(pred)
    q = sorted(times)
    i = j = n = 0
    while i < len(p) and j < len(q):
        if abs(p[i] - q[j]) <= 0.10000001:
            i += 1
            j += 1
            n += 1
        elif p[i] < q[j]:
            i += 1
        else:
            j += 1
    return n


def intervention(attacks, truth, edits, section):
    """Single-edit change to match count under the same one-to-one rule."""

    def identity(n):
        return (n.pitch, n.chair.section) if section else n.pitch

    def times(group):
        table = defaultdict(list)
        for n in group:
            table[identity(n)].append(n.start)
        return table

    predicted, expected = times(attacks), times(truth)
    out = []
    for e in edits:
        removed = times(attacks[i] for i in e.indices)
        added = times(e.notes)
        delta = 0
        for key in removed.keys() | added.keys():
            keep = predicted[key].copy()
            for v in removed[key]:
                keep.remove(v)
            delta += _match(keep + added[key], expected[key]) - _match(
                predicted[key], expected[key]
            )
        out.append(delta)
    return out


def masked(source, truth):
    # The unedited estimate is a credible positive only when the true
    # pitch and section occur nearby. Skip genuine alternative unisons.
    checks = defaultdict(list)

    def same(note):
        return any(
            abs(note.start - n.start) <= 0.10000001
            and note.pitch == n.pitch
            and note.chair.section == n.chair.section
            for n in truth
        )

    for probe, rows in zip(source["probes"], source["masked"], strict=True):
        choices = dict(zip(probe["roles"], rows, strict=True))
        events = {r: _attack(n) for r, n in zip(probe["roles"], probe["notes"], strict=True)}
        if not same(events["positive"]):
            continue
        positive = choices["positive"]["cost"]
        checks["presence"].append(positive <= -0.048)
        for k, r in choices.items():
            if k != "positive" and not same(events[k]):
                checks[k].append(r["cost"] > positive)
    return {k: [sum(v), len(v)] for k, v in checks.items()}


def evaluate(job):
    row, bank, root = job
    ref = load_reference(row, DEVELOPMENT, shift_controls=True)
    key = row["files"][0]["sha256"]
    report = json.loads((root / key / "report.json").read_text())
    original = CROSSFIT / "predictions" / key / "unisons"
    score = Score.load(original / "ledger.json")
    edits, study = load(bank, key, "joint")
    base = json.loads((bank / "trials" / key / "joint.json").read_text())
    mid = base["samples"] / 32000
    graded = {}
    methods = {}
    for arm, record in report["outputs"].items():
        name = record["arm"]
        if name not in graded:
            loc = original if name == "base" else root / key / name
            graded[name] = grade_score(None if "failure" in record else loc, ref, mid)
        methods[arm] = graded[name]
    dp = intervention(score.attacks, ref.attacks, edits, False)
    ds = intervention(score.attacks, ref.attacks, edits, True)
    options = [
        {
            "kind": e.kind,
            "pitch": p,
            "section": s,
            "count": len(e.notes) - len(e.indices),
            "improvement": study.trials[i].improvement,
        }
        for i, (e, p, s) in enumerate(zip(edits, dp, ds, strict=True))
    ]
    masks = {}
    for arm in MASKS:
        trial = json.loads((bank / "trials" / key / (arm + ".json")).read_text())
        masks[arm] = masked(trial, ref.attacks)
    return {
        "id": row["id"],
        "key": key,
        "work": row["work"],
        "sources": ref.diagnostics["sha256"],
        "coverage": ref.midi.diagnostics.get("score_midi_layout_supported", True),
        "scores": methods,
        "selected": report["selected"],
        "offers": options,
        "masked": masks,
        "failed": [k for k, v in report["outputs"].items() if "failure" in v],
    }


def summarize(rows, method, metric):
    entries = [r["scores"][method][metric] for r in rows]
    pooled = tally(*(sum(s[k] for s in entries) for k in ("correct", "predicted", "reference")))
    groups = defaultdict(list)
    for r, s in zip(rows, entries, strict=True):
        groups[r["work"]].append(s["f1"])
    works = {k: float(np.mean(v)) for k, v in groups.items()}
    return {"pooled": pooled, "macro": float(np.mean(list(works.values()))), "works": works}


def contrast(a, b):
    delta = np.array([v - b["works"][k] for k, v in a["works"].items()])
    draws = np.random.default_rng(6251).choice(delta, (20000, len(delta))).mean(1)
    return {
        "delta": delta.mean(),
        "interval": np.quantile(draws, [0.025, 0.975]).tolist(),
        "wins": int(sum(delta > 0)),
        "ties": int(sum(delta == 0)),
        "losses": int(sum(delta < 0)),
    }


def run(predicted, prediction_seal, bank, dest, workers):
    outputs = verify_run(Path.cwd(), predicted, prediction_seal)
    spec = json.loads((predicted / "freeze.json").read_text())
    verify_run(Path.cwd(), bank, spec["settings"]["bank"])
    inputs_spec = json.loads((bank / "freeze.json").read_text())
    rows = panels()["dev"]
    if {r["files"][0]["sha256"] for r in rows} != set(inputs_spec["settings"]["audio"]):
        raise ValueError("Unexpected input set")
    inputs = [
        predicted / "seal.json",
        *map(Path, outputs),
        Path(__file__).relative_to(Path.cwd()),
        *(
            Path("scripts") / (n + ".py")
            for n in ("chamber_data", "chamber_metrics", "chamber_reference", "beethoven_grade")
        ),
        *(f for r in rows for f in reference_files(r, DEVELOPMENT)),
    ]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[dest / "report.json"],
        settings={"prediction": prediction_seal, "scope": "previously graded URMP development"},
    )
    jobs = [(row, bank, predicted / "predictions") for row in rows]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate, jobs))
    summary = {}
    sample = results[0]["scores"]
    for method in sample:
        summary[method] = {metric: summarize(results, method, metric) for metric in sample[method]}
    comparison = {k: contrast(v, summary["base"][k]) for k, v in summary["joint"].items()}
    report = {"clips": results, "metrics": summary, "paired": comparison, "seal": prediction_seal}
    dump(dest / "report.json", report)
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Grades", digest)
    for arm, m in summary.items():
        print(
            arm,
            *[
                round(m[k]["macro"] * 100, 3)
                for k in (
                    "late_pitch100",
                    "late_section100",
                    "nominal_absolute_section_onset",
                    "nominal_absolute_section_span",
                )
            ],
            *(
                m[k]["pooled"]["correct"]
                for k in ("pitch100", "section100", "nominal_absolute_section_span")
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--predictions", type=Path, default=OUT)
    parser.add_argument("--seal", default=SEAL)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.predictions, args.seal, args.bank, args.dest, args.workers)
