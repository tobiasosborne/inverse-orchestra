"""Fixed-factor diagnostics on a locally supplied partial written reference."""

import argparse
import bisect
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from scripts.andante_audit import json_default, pairs, prf, verified
from scripts.andante_audit_compare import prediction_notes, ref_boundaries
from scripts.mahler_reference_grade import project_reference, read_musicxml


def diagnostic(prediction, sample, mapping, grid, factor):
    if "reference_section_map" in mapping:
        sample = project_reference(sample, mapping["reference_section_map"])
    part_map = mapping["prediction_part_map"]
    _, pred_bounds, _, _ = prediction_notes(prediction)
    raw, _ = read_musicxml(prediction, part_map)
    ref_bounds = ref_boundaries(grid)
    covered = {(c["part"], int(c["bar"])) for c in sample["coverage"]}
    ref = []
    for e in sample["events"]:
        onset = ref_bounds[e["bar"] - 1] + Fraction(e["offset"])
        ref.append(
            {
                "section": e["part"],
                "pitch": e["pitch"],
                "on": onset,
                "off": onset + Fraction(e["duration"]),
                "spelling": (e["step"], e["alter"], e["octave"]),
            }
        )
    pred = []
    outside = 0
    for e in raw:
        onset = (pred_bounds[e["bar"] - 1] + e["offset"]) * factor
        bar = bisect.bisect_right(ref_bounds, onset)
        if bar < 1 or bar > grid["physical_bar_count"] or (e["part"], bar) not in covered:
            outside += 1
            continue
        pred.append(
            {
                "section": e["part"],
                "pitch": e["pitch"],
                "on": onset,
                "off": onset + e["duration"] * factor,
                "spelling": e["spelling"],
            }
        )
    matched = pairs(pred, ref, Fraction(1, 12), True)

    def key(e):
        return e["section"], e["pitch"], e["on"], e["off"] - e["on"], tuple(e["spelling"])

    exact = sum((Counter(map(key, pred)) & Counter(map(key, ref))).values())
    return {
        "factor": str(factor),
        "covered_part_bars": len(covered),
        "reference_notes": len(ref),
        "predictions_inside_coverage": len(pred),
        "predictions_outside_coverage": outside,
        "pitch_onset_tolerance_1_over_12_quarter": prf(len(matched), len(pred), len(ref)),
        "exact_pitch_time_duration_spelling_ignoring_meter": prf(exact, len(pred), len(ref)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("prediction", "sample", "mapping", "grid"):
        p.add_argument("--" + name, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    hashes = {}
    for name in ("prediction", "sample", "mapping", "grid"):
        path, want = getattr(a, name), getattr(a, name + "_sha256")
        verified(path, want)
        hashes[name] = want
    sample = json.loads(Path(a.sample).read_text())
    mapping = json.loads(Path(a.mapping).read_text())
    grid = json.loads(Path(a.grid).read_text())
    result = {
        "kind": "development-only fixed-factor timing diagnostic; not strict meter grade",
        "inputs": hashes,
        "factors": [
            diagnostic(a.prediction, sample, mapping, grid, f)
            for f in (Fraction(1), Fraction(1, 2))
        ],
        "limitations": [
            "partial coverage and development selection",
            "does not require declared meter or detect rests independently",
            "factor one-half is applied after grading and cannot repair delivered notation",
        ],
    }
    with Path(a.output).open("x") as out:
        json.dump(result, out, indent=2, default=json_default)
        out.write("\n")


if __name__ == "__main__":
    main()
