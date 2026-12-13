"""Find navigation hypotheses and test them on perturbed, repeated score excerpts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.reprise import discover
from experiments.reprise.compare import agreement, align
from symphony.score import Attack, Bar, Chair, Score, Written

from .duet_data import dump


def diagnose(score):
    phrases = []
    for pair in discover(score):
        linked = align(score, pair)
        phrases.append(
            pair.report() | {"agreement_counts": agreement(score, linked), "events": linked}
        )
    return {"bars": len(score.bars), "notes": len(score.notes), "repetitions": phrases}


def view(source, indexes, rng, *, nudge=0.0, drop=0.0, mistaken=0.0):
    """Disturb only onsets and pitches. Durations and chair labels play no role in discovery."""
    notes = []
    attacks = []
    meters = []
    start = 0
    for index in indexes:
        bar, items = source[index]
        width = bar.stop - bar.start
        measures = Bar(start, start + width, *bar.meter)
        meters.append(measures)
        slots = defaultdict(int)
        for t, p in items:
            if rng.random() < drop:
                continue
            if rng.random() < mistaken:
                p = int(np.clip(p + rng.choice([-12, -1, 1, 12]), 0, 127))
            if rng.random() < nudge:
                t += int(rng.choice([-1, 1])) * round(width / 24)
            tick = start + max(0, min(width - 1, t))
            slots[tick, p] += 1
            chair = Chair(8, slots[tick, p])
            notes.append(Written(len(attacks), tick, tick + 1))
            attacks.append(Attack(tick / 48, (tick + 1) / 48, p, chair, 75, 1.0, 1.0))
        start += width
    return Score(tuple(meters), ((0, 0.0), (start, start / 48)), tuple(attacks), tuple(notes))


def stress(score, rng, *, tries=8):
    """Inject defects independently into both copies of each phrase.

    The near-negative control keeps every bar of the second pass but shuffles
    its order. It may still contain genuine fragments of shorter repeats.
    """
    bars = [(b, []) for b in score.bars]
    for n, a in score.rows():
        i, t = score.locate(n.start)
        bars[i][1].append((t, a.pitch))
    trials = []
    for d in (6, 10, 16):
        for _ in range(tries):
            if len(bars) < d + 4:
                continue
            start = int(rng.integers(2, len(bars) - d - 1))
            section = list(range(start, start + d))
            if any(
                bars[i][0].short for i in [*section, start - 1, start - 2, start + d, start + d + 1]
            ):
                continue
            decoy = list(rng.permutation(section))
            while any(a == b for a, b in zip(section, decoy, strict=True)):
                decoy = list(rng.permutation(section))
            options = {
                "exact": (section, {}),
                "noisy": (section, {"drop": 0.12, "nudge": 0.32, "mistaken": 0.07}),
                "shuffled": (decoy, {"drop": 0.12, "nudge": 0.32, "mistaken": 0.07}),
            }
            trial = {"start": start, "period": d}
            for name, (other, settings) in options.items():
                example = view(
                    bars,
                    [start - 2, start - 1, *section, *other, start + d, start + d + 1],
                    rng,
                    **settings,
                )
                hypotheses = discover(example)
                trial[name] = {
                    "exact": any(t.length == d and t.first == 2 for t in hypotheses),
                    "near": any(t.length == d and abs(t.first - 2) <= 1 for t in hypotheses),
                    "any": bool(hypotheses),
                }
            trials.append(trial)
    return trials


def exercise(paths):
    rows = []
    rng = np.random.default_rng(7461)
    for path in sorted(paths):
        scores = stress(Score.load(path), rng)
        rows.extend({"ledger": file_sha256(path), **r} for r in scores)
    counts = {
        arm: {k: sum(r[arm][k] for r in rows) for k in ("exact", "near", "any")}
        for arm in ("exact", "noisy", "shuffled")
    }
    return {"counts": counts, "n": len(rows), "trials": rows}


def run(paths, out, controls=False):
    data = []
    if controls:
        from .metre_rank_data import catalog

        table = catalog()
        data = [table[k][0] for k in json.loads(Path("runs/chamber/dev.json").read_bytes())]
    scores = {file_sha256(p): p for p in paths}
    if not scores or len(scores) != len(paths):
        raise ValueError("Expected distinct input scores")
    inputs = [
        *scores.values(),
        Path(__file__),
        "scripts/duet_data.py",
        "symphony/score.py",
        "orchestra/parts.py",
        *Path("experiments/reprise").glob("*.py"),
    ]
    outputs = [out / (key + ".json") for key in scores]
    if controls:
        inputs.extend(["scripts/metre_rank_data.py", "runs/chamber/dev.json", *data])
        outputs.append(out / "controls.json")
    record = begin_run(
        Path.cwd(),
        out,
        inputs=inputs,
        outputs=outputs,
        settings={"control_seed": 7461, "development_only": True},
    )
    for key, path in scores.items():
        report = diagnose(Score.load(path))
        dump(out / (key + ".json"), report | {"score": key})
        print(path, [r["first"] for r in report["repetitions"]], flush=True)
    if controls:
        report = exercise(data)
        dump(out / "controls.json", report)
        print(report["n"], report["counts"], flush=True)
    digest = record.seal()
    verify_run(Path.cwd(), out, digest)
    print("Navigation seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledgers", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--controls", action="store_true")
    args = p.parse_args()
    run(args.ledgers, args.out, args.controls)
