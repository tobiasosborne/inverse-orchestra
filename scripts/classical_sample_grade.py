"""Grade manually audited complete part/bar cells from public-domain prints.

This partial-coverage scorer does not access a recording or fit alignment.
Reference samples are opened only after the sealed-prediction gate succeeds.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from experiments.provenance import file_sha256
from scripts.classical_gate import local, verify_seal
from scripts.classical_grade import (
    _metrics,
    distinct_sources,
    inspect_xml,
    prediction_identity,
    verify_mapping,
)

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def expected_bars(total):
    """Physical bar ordinals in the predeclared eight three-measure windows."""
    if type(total) is not int or total < 1:
        raise ValueError("State the number of physical measures")
    if total < 3:
        return set(range(1, total + 1))
    return {1 + i * (total - 3) // 7 + j for i in range(8) for j in range(3)}


def verify_design(sample, parts, coverage):
    expected = {(c, b) for c in parts for b in expected_bars(sample.get("total_bars"))}
    missing = {}
    for entry in sample.get("omissions", []):
        key = entry["part"], entry["bar"]
        reason = entry["reason"]
        if (
            type(key[1]) is not int
            or key in coverage
            or key in missing
            or not isinstance(reason, str)
            or not reason.strip()
        ):
            raise ValueError("Invalid omission record")
        missing[key] = reason
    if set(missing) | set(coverage) != expected:
        raise ValueError("Window has incomplete source-part coverage or unexpected bars")


def verify_sample(sample):
    if sample.get("format") != "classical-score-sample/1":
        raise ValueError("Unrecognized sample format")
    parts = sample.get("source_parts")
    if not isinstance(parts, list) or not parts or len(set(parts)) != len(parts):
        raise ValueError("Declare distinct source part identities")
    coverage = {}
    bar_grid = {}
    for cell in sample.get("coverage", []):
        part, bar = cell["part"], cell["bar"]
        if part not in parts or type(bar) is not int or bar < 1:
            raise ValueError("Invalid source cell")
        key = part, bar
        if key in coverage:
            raise ValueError("Duplicate source cell")
        meter = tuple(cell["meter"])
        if len(meter) != 2 or any(type(x) is not int or x <= 0 for x in meter):
            raise ValueError("Invalid cell meter")
        length = Fraction(cell["length"])
        if length <= 0 or length > Fraction(4 * meter[0], meter[1]):
            raise ValueError("Invalid cell length")
        if bar in bar_grid and bar_grid[bar] != (meter, length):
            raise ValueError("Source cells disagree on the physical bar grid")
        bar_grid[bar] = meter, length
        coverage[key] = meter, length
    if not coverage:
        raise ValueError("No verified cells")
    verify_design(sample, parts, coverage)
    notes = []
    for e in sample.get("events", []):
        key = e["part"], e["bar"]
        if key not in coverage:
            raise ValueError("Reference attack outside its source cell")
        on, duration = Fraction(e["offset"]), Fraction(e["duration"])
        if on < 0 or on >= coverage[key][1] or duration <= 0:
            raise ValueError("Invalid written attack position or duration")
        step, alter, octave, pitch = e["step"], e["alter"], e["octave"], e["pitch"]
        if (
            step not in STEPS
            or type(alter) is not int
            or type(octave) is not int
            or type(pitch) is not int
        ):
            raise ValueError("Unsupported reference pitch spelling")
        if pitch != 12 * (octave + 1) + STEPS[step] + alter:
            raise ValueError("Concert pitch and spelling disagree")
        notes.append(
            {
                "part": e["part"],
                "bar": e["bar"],
                "offset": on,
                "duration": duration,
                "pitch": pitch,
                "spelling": (step, alter, octave),
            }
        )
    return parts, coverage, notes


def compare(sample, prediction, sections):
    parts, coverage, reference = verify_sample(sample)
    predicted_parts = set(prediction["meters_part_labels"])
    if not (set(parts) | predicted_parts) <= set(sections):
        raise ValueError("Section projection must explicitly map every source and prediction part")
    source_groups = defaultdict(set)
    for part in parts:
        source_groups[sections[part]].add(part)
    bar_groups = defaultdict(set)
    for part, bar in coverage:
        bar_groups[sections[part], bar].add(part)
    if any(members != source_groups[section] for (section, _), members in bar_groups.items()):
        raise ValueError("Section projection has incomplete source-part coverage")

    def key_ref(e, projected):
        meter, length = coverage[e["part"], e["bar"]]
        return (
            sections[e["part"]] if projected else e["part"],
            e["bar"],
            meter,
            length,
            e["offset"],
            e["pitch"],
            tuple(e["spelling"]),
            e["duration"],
        )

    pred_inside = [e for e in prediction["notes"] if (e["part"], e["bar"]) in coverage]
    pred_section_inside = [
        e for e in prediction["notes"] if (sections[e["part"]], e["bar"]) in bar_groups
    ]

    def key_pred(e, projected):
        meter = prediction["meters"][e["part"], e["bar"]]
        length = prediction["grid"][e["bar"] - 1][1]
        return (
            sections[e["part"]] if projected else e["part"],
            e["bar"],
            meter,
            length,
            e["offset"],
            e["pitch"],
            tuple(e["spelling"]),
            e["duration"],
        )

    def tally(projected):
        ref = Counter(key_ref(e, projected) for e in reference)
        chosen = pred_section_inside if projected else pred_inside
        pred = Counter(key_pred(e, projected) for e in chosen)
        matched = ref & pred
        all_parts = sorted(
            {p[0] for p in ref}
            | {p[0] for p in pred}
            | {sections[p] if projected else p for p, _ in coverage}
        )
        by_part = {}
        for part in all_parts:
            n = sum(v for k, v in ref.items() if k[0] == part)
            m = sum(v for k, v in pred.items() if k[0] == part)
            t = sum(v for k, v in matched.items() if k[0] == part)
            by_part[part] = _metrics(t, m, n)
        return {
            "total": _metrics(sum(matched.values()), sum(pred.values()), sum(ref.values())),
            "by_part": by_part,
        }

    return {
        "kind": "partial-cell exact written score; no fitted alignment",
        "part_identity": tally(False),
        "section": tally(True),
        "covered_part_bars": len(coverage),
        "predictions_inside_coverage": len(pred_inside),
        "predictions_outside_coverage": len(prediction["notes"]) - len(pred_inside),
        "section_predictions_inside_coverage": len(pred_section_inside),
        "section_predictions_outside_coverage": len(prediction["notes"]) - len(pred_section_inside),
        "key_signature_grid": "not scored by the partial-cell schema",
        "reference_grace_and_unpitched": "excluded; review separately",
        "prediction_excluded": {
            "grace": prediction["grace_notes_excluded"],
            "unpitched": prediction["unpitched_notes_excluded"],
        },
    }


def check_review(review, sample_sha):
    if (
        review.get("format") != "classical-sample-review/1"
        or review.get("sample_sha256") != sample_sha
    ):
        raise ValueError("Missing review or sample digest mismatch")
    if review.get("comparison_mode") not in ("literal-written", "performance-unrolled"):
        raise ValueError("Declare literal or performance-unrolled comparison mode")
    required = (
        "concert_pitch",
        "printed_score_checked",
        "absolute_bars_checked",
        "repeat_traversal_checked",
        "part_identities_checked",
        "complete_cells_checked",
    )
    if not all(review.get("checks", {}).get(x) is True for x in required):
        raise ValueError("Sample review is incomplete")
    if not isinstance(review.get("notes"), str) or not review["notes"].strip():
        raise ValueError("Document independent checking and unresolved issues")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("seal", "prediction", "sample", "mapping", "review"):
        p.add_argument("--" + name, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--comparison-mode",
        choices=("literal-written", "performance-unrolled"),
        default="literal-written",
    )
    a = p.parse_args()
    root = Path.cwd().resolve()
    sealed = verify_seal(root, a.seal, a.seal_sha256)
    variant, primary, roster = prediction_identity(root, sealed, a.prediction, a.prediction_sha256)
    private = root / "runs/classical/private/reference"
    for name in ("sample", "mapping", "review"):
        if not local(root, getattr(a, name)).is_relative_to(private):
            raise ValueError("Sample, mapping and review must stay in the private bundle")
    output = local(root, a.output)
    if not output.is_relative_to(root / "outputs/classical") or output.exists():
        raise ValueError("Output must be a new local grade")
    for name in ("prediction", "sample", "mapping", "review"):
        path = local(root, getattr(a, name))
        if file_sha256(path) != getattr(a, name + "_sha256").lower():
            raise ValueError(f"{name} digest mismatch")
    review = json.loads(local(root, a.review).read_text())
    check_review(review, a.sample_sha256.lower())
    if review["comparison_mode"] != a.comparison_mode:
        raise ValueError("Sample review and declared comparison mode differ")
    sources = review.get("source_digests")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Provide the reviewed printed source digest")
    distinct_sources(a, sources)
    for name, digest in sources.items():
        path = local(root, name)
        if not path.is_relative_to(private) or file_sha256(path) != digest:
            raise ValueError("A reviewed source is missing, outside the private bundle, or changed")
    mapping = json.loads(local(root, a.mapping).read_text())
    verify_mapping(roster, mapping, review, a.mapping_sha256)
    prediction = inspect_xml(local(root, a.prediction), mapping["prediction_parts"])
    prediction["meters_part_labels"] = set(mapping["prediction_parts"].values())
    sample = json.loads(local(root, a.sample).read_text())
    result = compare(sample, prediction, mapping["sections"])
    result.update(
        variant=variant,
        primary_variant=primary,
        primary_protocol=variant == primary and a.comparison_mode == "literal-written",
        total_bars=sample["total_bars"],
        omissions=sample.get("omissions", []),
        seal_sha256=a.seal_sha256,
        prediction_sha256=a.prediction_sha256,
        sample_sha256=a.sample_sha256,
        mapping_sha256=a.mapping_sha256,
        review_sha256=a.review_sha256,
        sample_review=review,
    )
    with output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
