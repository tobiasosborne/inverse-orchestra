"""After grading, quantify how much clock disagreement a global rate and origin can explain."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run

from .duet_data import dump
from .live_acquire import inventory, prediction_records
from .live_grader import read_reference

RATES = tuple(map(Fraction, ("1", "1/2", "2", "2/3", "3/2", "1/3", "3", "3/4", "4/3", "1/4", "4")))
GRADE = "ff9aea7d7f7c177e40f01cdaf9e0ee871f61fa466e94c17475f247e809f34aae"
SEAL = "faad28d856b72f42d7c5b27d32cf26969ae5025ecbe54284bcb4f27242633ad7"


def profile(quarters, target, tolerance=0.125, radius=8):
    """Residual after one fixed transformation per recording. Highly optimistic by design."""
    if len(quarters) != len(target) or not len(target):
        raise ValueError("Expected paired performance anchors")
    if not np.isfinite(quarters).all() or not np.isfinite(target).all():
        raise ValueError("Missing position")
    observed = np.asarray(quarters)
    gold = np.asarray(target)
    zero = int(np.sum(np.abs(observed - gold) <= tolerance))
    shift = np.arange(-radius * 24, radius * 24 + 1)
    choices = []
    for rate in RATES:
        errors = np.sort(observed * float(rate) - gold)
        right = errors.searchsorted(shift / 24 + tolerance, side="right")
        left = errors.searchsorted(shift / 24 - tolerance)
        m = int(np.max(right - left))
        index = min(np.flatnonzero(right - left == m), key=lambda i: abs(shift[i]))
        choices.append((m, int(shift[index]), rate))
    best = max(choices, key=lambda p: (p[0], p[2] == 1, -abs(p[1])))

    def report(choice):
        count, ticks, r = choice
        return {
            "correct": count,
            "accuracy": count / len(gold),
            "factor": str(r),
            "subtract_quarters": str(Fraction(ticks, 24)),
        }

    return {
        "anchors": len(gold),
        "unadjusted": report((zero, 0, Fraction(1))),
        "origin_only": report(choices[0]),
        "rate_and_origin": report(best),
    }


def run(folder, out):
    predictions = prediction_records(Path.cwd(), folder, SEAL)
    summary = folder / "grading/report.json"
    if file_sha256(summary) != GRADE:
        raise ValueError("Changed original live comparison")
    study = json.loads(summary.read_bytes())
    if study["prediction_seal"] != SEAL:
        raise ValueError("Forecast and grade do not match")
    sources = [
        Path(__file__),
        "scripts/live_acquire.py",
        "scripts/live_grader.py",
        "scripts/duet_data.py",
        "experiments/conductor/clock.py",
        summary,
        folder / "seal.json",
        "benchmarks/chamber-live-sources.json",
    ]
    table = inventory()["recordings"]
    records = []
    for row in table:
        path = folder / "grading/alignment" / (row["id"] + ".csv")
        if file_sha256(path) != study["reference_files"]["alignment/" + path.name]:
            raise ValueError("Performance annotation changed")
        sources.append(path)
        key = row["audio"]["sha256"]
        arms = predictions[key]["ungrouped"]
        sources.extend(folder / "predictions" / key / "ungrouped" / (arm + ".json") for arm in arms)
        records.append((row["id"], path, arms))
    report = out / "diagnosis.json"
    stamp = begin_run(
        Path.cwd(),
        out,
        inputs=sources,
        outputs=[report],
        settings={
            "first_grade": GRADE,
            "posthoc": True,
            "shifts": "8 quarters either way, step 1/24",
            "factors": list(map(str, RATES)),
            "tolerance": "1/8",
        },
    )
    values = {}
    for name, path, arms in records:
        ref = read_reference(path)
        truth = np.array([float(n.quarter) for n in ref.attacks])
        result = {}
        for arm, record in arms.items():
            predicted = Clock.from_dict(record["clock"]).position([n.start for n in ref.attacks])
            item = profile(predicted, truth)
            verified = study["per_recording"]["ungrouped"][arm][name]["clock_within_eighth_quarter"]
            if (
                item["unadjusted"]["correct"] != verified["correct"]
                or item["anchors"] != verified["reference"]
            ):
                raise ValueError("Different first clock counts")
            result[arm] = item
        values[name] = result
    dump(report, values)
    digest = stamp.seal()
    verify_run(Path.cwd(), out, digest)
    print("Clock diagnostic seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("outputs/chamber-live/first"))
    p.add_argument("--out", type=Path, default=Path("outputs/chamber-live/clock-audit"))
    args = p.parse_args()
    run(args.run, args.out)
