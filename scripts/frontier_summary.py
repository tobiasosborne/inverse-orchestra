"""Publish only aggregate counts, grouped results and links to the two sealed comparisons."""

import argparse
import json
from pathlib import Path

from experiments.provenance import verify_run

from .frontier_check import CHECKS
from .frontier_grade import FIRST, METRICS

EXTRA = "d6fdb4e3b4c2d41713ffb22ce704f64599c80ff6075e2601ed55347a178d8633"


def summary():
    reports = {}
    receipts = {}
    for system, (pred, seal, grade, digest) in CHECKS.items():
        verify_run(Path.cwd(), pred, seal)
        verify_run(Path.cwd(), grade, digest)
        reports[system] = json.loads((grade / "grades.json").read_bytes())
        receipts[system] = {"predictions": seal, "grade": digest}
    check = FIRST.parent / "checks"
    verify_run(Path.cwd(), check, EXTRA)
    extra = json.loads((check / "check.json").read_bytes())
    receipts["cross_check"] = EXTRA
    out = {
        "seals": receipts,
        "stage": "retrospective, all F1 values in [0,1]",
        "independent_onset_checks": extra["verified_tallies"],
    }
    for panel in ("bsed", "urmp"):
        left = reports["dettato"][panel]
        right = reports["yourmt3"][panel]
        if left["works"] != right["works"] or any(
            x["ours"] != y["ours"]
            or x["recording"] != y["recording"]
            or x["other_failure"]
            or y["other_failure"]
            for x, y in zip(left["items"], right["items"], strict=True)
        ):
            raise ValueError("Inconsistent comparison panels")
        rows = {}
        for metric in METRICS:
            a, b = (r["summary"][metric] for r in (left, right))
            if a["ours"] != b["ours"]:
                raise ValueError("Different project averages")
            rows[metric] = {
                "ours": a["ours"],
                "dettato": a["other"],
                "yourmt3": b["other"],
                "paired_ours_minus": {
                    s: {k: v[k] for k in ("difference", "interval", "wins", "ties")}
                    for s, v in (("dettato", a), ("yourmt3", b))
                },
            }
        out[panel] = {"recordings": left["recordings"], "groups": left["works"], "metrics": rows}
    official = reports["dettato"]["phenicx"]
    if reports["yourmt3"]["phenicx"]["published"] != official["published"]:
        raise ValueError("The published score changed")
    out["phenicx"] = {
        "public_protocol": {**official, "yourmt3": reports["yourmt3"]["phenicx"]["yourmt3"]},
        "extra_section_test": extra["means"],
        "extra_counts": extra["phenicx"],
        "count_order": ["matches", "predicted", "reference"],
    }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    dest = p.parse_args().out
    blob = json.dumps(summary(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with dest.open("x", encoding="utf-8") as f:
        f.write(blob)
