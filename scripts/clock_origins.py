"""Post-grade clock diagnostics on an explicitly exposed performance panel.

Recentering removes leading time on the grading side alone. Per-take
scales, shifts and transpositions are diagnostic oracles, not predictions.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.provenance import begin_run, verify_run
from symphony.score import Attack

from .beethoven_grade import read_musicxml, tally
from .chamber_metrics import _time_matches
from .clock_transfer import OUT, panel, verify
from .duet_data import dump
from .live_clock_audit import profile
from .live_grader import _live_panel, grade_written, read_attacks, read_reference

GRADE = Path("outputs/clock-transfer/grade")
FIRST = "97dd2e9460bcf270ba19512b68fcc8fb84562426a9e8de7cba48a4988c70a768"
VERDICT = "3684c176c135b7799b8bb5353d6e6487ca094b2e098d124c7ffb01e4fe18bb62"
ARMS = ("original", "entrance")
SHIFTS = (0, -1, 1, -2, 2, -12, 12)


def zero_notes(notes, field):
    earliest = min(getattr(n, field) for n in notes)
    return tuple(replace(n, **{field: getattr(n, field) - earliest}) for n in notes)


def recentered(score, ref):
    zero = replace(ref, notes=zero_notes(ref.notes, "quarter"))
    key = "elapsed_pitch_onset"
    source = grade_written(score, ref, section=False)[key]
    removed = grade_written(score, zero, section=False)[key]
    recut = replace(score, notes=zero_notes(score.notes, "elapsed"))
    normalized = grade_written(recut, zero, section=False)
    return {
        "unchanged": source,
        "remove_midi_lead": removed,
        "zero_both": normalized[key],
        "zero_both_named": normalized["elapsed_pitch_named_span"],
    }


def shift_control(notes, ref):
    result = {
        k: _time_matches(
            notes,
            ref.attacks,
            0.10,
            lambda n, k=k: n.pitch + k if isinstance(n, Attack) else n.pitch,
        )
        for k in SHIFTS
    }
    best = max(result, key=lambda k: result[k]["f1"])
    return {"observed": result[0], "best": result[best], "semitones": best}


def examine(row):
    ident, h = row["id"], row["audio"]["sha256"]
    folder = OUT / "predictions" / h
    ref = read_reference(OUT / "grading" / (ident + ".csv"))
    lead = min(n.quarter for n in ref.notes)
    info = {"lead": str(lead), "shift": shift_control(read_attacks(folder / "attacks.json"), ref)}
    times = np.array([a.start for a in ref.attacks])
    ticks = np.array([float(a.quarter - lead) for a in ref.attacks])
    for arm in ARMS:
        receipt = json.loads((folder / (arm + ".json")).read_bytes())
        part = read_musicxml(folder / receipt["musicxml"], receipt["part_map"], concert_pitch=True)
        positions = Clock.from_dict(receipt["clock"]).position(times)
        diagnostic = profile(positions, ticks)
        counts = recentered(part, ref)
        for key in ("unadjusted", "origin_only", "rate_and_origin"):
            counts[key] = tally(diagnostic[key]["correct"], len(times), len(times))
        info[arm] = {"results": counts, "ceiling": diagnostic}
    return ident, info


def main(out, workers):
    verify(OUT, FIRST)
    verify_run(Path.cwd(), GRADE, VERDICT)
    first = json.loads((GRADE / "grades.json").read_bytes())
    rows = panel()["recordings"]
    target = out / "diagnostics.json"
    job = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            "scripts/live_clock_audit.py",
            "scripts/live_grader.py",
            "scripts/chamber_metrics.py",
            "scripts/clock_transfer.py",
            "scripts/beethoven_grade.py",
            "scripts/duet_data.py",
            GRADE / "seal.json",
            GRADE / "grades.json",
            OUT / "seal.json",
            *(OUT / "grading" / (r["id"] + ".csv") for r in rows),
        ],
        outputs=[target],
        settings={
            "diagnostic_after_first_grade": True,
            "forecast": FIRST,
            "grade": VERDICT,
            "pitch_oracle": list(SHIFTS),
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        results = dict(pool.map(examine, rows))
    summaries = {}
    for arm in ARMS:
        for i, item in results.items():
            published = first["per_recording"][arm][i]
            if (
                item[arm]["results"]["unchanged"] != published["elapsed_pitch_onset"]
                or item["shift"]["observed"] != published["pitch100"]
            ):
                raise ValueError(f"Different grade on the original control for {arm} {i}")
        summaries[arm] = _live_panel({i: v[arm]["results"] for i, v in results.items()}, rows)
    dump(target, {"summary": summaries, "recordings": results})
    seal = job.seal()
    verify_run(Path.cwd(), out, seal)
    for k, data in summaries.items():
        print(k, {m: round(v["mean_f1"] * 100, 2) for m, v in data["work_balanced"].items()})
    print("Diagnostic seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/clock-transfer/origins"))
    p.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = p.parse_args()
    main(args.out, args.workers)
