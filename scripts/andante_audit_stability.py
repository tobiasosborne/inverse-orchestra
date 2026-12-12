"""Pairwise stability of sealed predictions, independent of any reference score."""

import argparse
import csv
import itertools
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from scripts.andante_audit import pairs, prf, verified
from scripts.andante_audit_compare import onset_report, prediction_notes
from scripts.mahler_reference_grade import read_musicxml


def desk_events(path):
    root = ET.parse(path).getroot()
    mapping = {p.get("id"): p.findtext("part-name") for p in root.findall("./part-list/score-part")}
    _, boundaries, _, _ = prediction_notes(path)
    raw, _ = read_musicxml(path, mapping)
    return [
        {
            "section": e["part"],
            "pitch": e["pitch"],
            "on": boundaries[e["bar"] - 1] + e["offset"],
            "off": boundaries[e["bar"] - 1] + e["offset"] + e["duration"],
        }
        for e in raw
    ]


def exact_intersection(a, b):
    def key(e):
        return e["section"], e["pitch"], e["on"], e["off"]

    ca, cb = Counter(map(key, a)), Counter(map(key, b))
    return prf(sum((ca & cb).values()), sum(ca.values()), sum(cb.values()))


def source_rows(path):
    with Path(path).open(newline="") as f:
        data = [row for row in csv.DictReader(f) if int(row["source"]) >= 0]
    result = defaultdict(list)
    for row in data:
        result[(int(row["source"]), int(row["midi_pitch"]))].append(row)
    return result


def source_stability(left, right):
    """Use a source ID only when it names one event on both sides."""
    common = left.keys() & right.keys()
    unique = [key for key in common if len(left[key]) == len(right[key]) == 1]
    identical_fields = {}
    for field in ("staff", "desk", "voice", "measure", "tick", "length_ticks"):
        identical_fields[field] = sum(left[k][0][field] == right[k][0][field] for k in unique)
    return {
        "left_unique_source_pitch_keys": sum(len(v) == 1 for v in left.values()),
        "right_unique_source_pitch_keys": sum(len(v) == 1 for v in right.values()),
        "shared_source_pitch_keys": len(common),
        "unique_shared_keys": len(unique),
        "ambiguous_shared_keys_excluded": len(common) - len(unique),
        "same_field_counts_among_unique_shared": identical_fields,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--item",
        nargs=5,
        action="append",
        metavar=("LABEL", "XML", "XML_SHA", "CSV", "CSV_SHA"),
        required=True,
    )
    p.add_argument("--output", required=True)
    a = p.parse_args()
    items = {}
    for label, xml, xml_sha, csv_path, csv_sha in a.item:
        if label in items:
            raise ValueError("duplicate label")
        verified(xml, xml_sha)
        verified(csv_path, csv_sha)
        notes, bounds, _, _ = prediction_notes(xml)
        items[label] = {
            "notes": notes,
            "desks": desk_events(xml),
            "source": source_rows(csv_path),
            "xml_sha256": xml_sha,
            "csv_sha256": csv_sha,
            "bars": len(bounds) - 1,
        }
    results = {}
    for (ln, left), (rn, right) in itertools.combinations(items.items(), 2):
        matched = pairs(left["desks"], right["desks"], Fraction(1, 12), True)
        results[ln + "__" + rn] = {
            "section_onsets": onset_report(left["notes"], right["notes"]),
            "desk_onsets": prf(len(matched), len(left["desks"]), len(right["desks"])),
            "desk_onset_pitch_duration_exact": exact_intersection(left["desks"], right["desks"]),
            "source_identity": source_stability(left["source"], right["source"]),
        }
    output = {
        "kind": "prediction-to-prediction stability; agreement does not imply correctness",
        "inputs": {
            k: {"xml_sha256": v["xml_sha256"], "csv_sha256": v["csv_sha256"], "bars": v["bars"]}
            for k, v in items.items()
        },
        "pairs": results,
    }
    with Path(a.output).open("x") as out:
        json.dump(output, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
