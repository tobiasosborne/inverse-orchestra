"""Fail-closed, exact written comparison for a separately audited concert score.

The CLI refuses to open a reference before verifying an independently retained
first-prediction seal. This module contains no music from the planned test.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

from experiments.provenance import file_sha256
from scripts.classical_gate import local, verify_seal
from scripts.mahler_reference_grade import read_musicxml, resolve_parts
from symphony.score import Chair


def _metrics(matched, prediction, reference):
    return {
        "matched": matched,
        "predicted": prediction,
        "reference": reference,
        "precision": matched / prediction if prediction else None,
        "recall": matched / reference if reference else None,
        "f1": 2 * matched / (prediction + reference) if prediction + reference else None,
    }


def _root(path):
    root = ET.parse(path).getroot()
    if root.tag != "score-partwise":
        raise ValueError("Expected uncompressed, unnamespaced, partwise MusicXML")
    return root


def _measure(part):
    divisions = None
    meter = None
    rows = []
    for measure in part.findall("measure"):
        cursor = extent = Fraction(0)
        last_onset = None
        for x in measure:
            if x.tag == "attributes":
                if x.findtext("divisions"):
                    divisions = int(x.findtext("divisions"))
                    if divisions <= 0:
                        raise ValueError("Invalid divisions")
                time = x.find("time")
                if time is not None:
                    beats, beat_type = time.findtext("beats"), time.findtext("beat-type")
                    if (
                        not beats
                        or not beat_type
                        or not beats.isdecimal()
                        or not beat_type.isdecimal()
                    ):
                        raise ValueError("Unsupported or ambiguous time signature")
                    meter = int(beats), int(beat_type)
                    if min(meter) <= 0:
                        raise ValueError("Invalid time signature")
            elif x.tag in ("backup", "forward"):
                if divisions is None:
                    raise ValueError("Missing divisions")
                dur = Fraction(int(x.findtext("duration")), divisions)
                cursor += dur if x.tag == "forward" else -dur
                if cursor < 0:
                    raise ValueError("Backup before measure start")
                extent = max(extent, cursor)
            elif x.tag == "note" and x.find("grace") is None:
                if divisions is None:
                    raise ValueError("Missing divisions")
                dur = Fraction(int(x.findtext("duration", "0")), divisions)
                if dur <= 0:
                    raise ValueError("Nonpositive non-grace duration")
                chord = x.find("chord") is not None
                if chord:
                    if last_onset is None:
                        raise ValueError("Orphan chord")
                    start = last_onset
                else:
                    start = cursor
                    last_onset = cursor
                    cursor += dur
                extent = max(extent, start + dur)
        if meter is None or extent <= 0:
            raise ValueError("Missing meter or unsupported empty measure")
        rows.append((meter, extent))
    if not rows:
        raise ValueError("Part has no measures")
    return rows


def _keys(part):
    current = None
    result = []
    for measure in part.findall("measure"):
        for attributes in measure.findall("attributes"):
            key = attributes.find("key")
            if key is not None:
                fifths = key.findtext("fifths")
                if fifths is None:
                    raise ValueError("Unsupported nontraditional key signature")
                current = (int(fifths), key.findtext("mode"))
        result.append(current)
    return result


def inspect_xml(path, mapping):
    """Reject unsafe score structures and require an explicit map of all parts."""
    root = _root(path)
    repeat_nodes = root.findall(".//repeat") + root.findall(".//ending")
    jump_nodes = root.findall(".//segno") + root.findall(".//coda")
    for sound in root.findall(".//sound"):
        if any(sound.get(k) is not None for k in ("dacapo", "dalsegno", "tocoda", "fine")):
            jump_nodes.append(sound)
    if repeat_nodes or jump_nodes:
        raise ValueError(
            "Repeats or navigation require an independently verified realized reference"
        )
    if root.findall(".//multiple-rest"):
        raise ValueError("Expand multi-measure rests explicitly before grading")
    resolved, ignored = resolve_parts(root, mapping)
    parts = root.findall("part")
    ids = [p.get("id") for p in parts]
    if ignored or len(ids) != len(set(ids)) or set(ids) != set(resolved):
        raise ValueError("Every score part must have one explicit mapping")
    if len(set(resolved.values())) != len(resolved):
        raise ValueError("Part identities must be distinct; use explicit section projection later")
    grids = [_measure(p) for p in parts]
    if not grids or any(g != grids[0] for g in grids[1:]):
        raise ValueError("Part measure extents or meters disagree")
    for i, (meter, extent) in enumerate(grids[0]):
        nominal = Fraction(4 * meter[0], meter[1])
        if extent > nominal or (extent < nominal and i not in (0, len(grids[0]) - 1)):
            raise ValueError("Unexpected interior incomplete or overfull measure")
    keys = [_keys(p) for p in parts]
    if any(k != keys[0] for k in keys[1:]):
        raise ValueError("Part key signatures disagree in concert-pitch score")
    notes, meters = read_musicxml(path, mapping)
    return {
        "notes": notes,
        "keys": keys[0],
        "meters": meters,
        "grid": grids[0],
        "grace_notes_excluded": len(root.findall(".//note/grace")),
        "unpitched_notes_excluded": len(root.findall(".//note/unpitched")),
        "part_ids": ids,
    }


def _note_key(event, meters, grid, projection):
    part = projection[event["part"]]
    meter = meters.get((event["part"], event["bar"]))
    if meter is None:
        raise ValueError("Note without meter")
    return (
        part,
        event["bar"],
        meter,
        grid[event["bar"] - 1][1],
        event["offset"],
        event["pitch"],
        tuple(event["spelling"]),
        event["duration"],
    )


def compare(reference, prediction, section_map):
    """Exact absolute bars and positions; no shift, tuning or inferred assignments."""
    parts = {e["part"] for item in (reference, prediction) for e in item["notes"]}
    if not parts <= set(section_map):
        raise ValueError(f"Section projection missing labels: {sorted(parts - set(section_map))}")
    identity = {p: p for p in parts}

    def counts(projection):
        ref = Counter(
            _note_key(e, reference["meters"], reference["grid"], projection)
            for e in reference["notes"]
        )
        pred = Counter(
            _note_key(e, prediction["meters"], prediction["grid"], projection)
            for e in prediction["notes"]
        )
        both = ref & pred
        summary = _metrics(sum(both.values()), sum(pred.values()), sum(ref.values()))
        by_part = {}
        for p in sorted({k[0] for k in ref} | {k[0] for k in pred}):
            rr = sum(n for k, n in ref.items() if k[0] == p)
            pp = sum(n for k, n in pred.items() if k[0] == p)
            tt = sum(n for k, n in both.items() if k[0] == p)
            by_part[p] = _metrics(tt, pp, rr)
        return {"total": summary, "by_part": by_part}

    ref_grid, pred_grid = reference["grid"], prediction["grid"]
    matched_bars = sum(a == b for a, b in zip(ref_grid, pred_grid))
    ref_keys, pred_keys = reference["keys"], prediction["keys"]
    known_reference = sum(x is not None for x in ref_keys)
    known_prediction = sum(x is not None for x in pred_keys)
    matching_keys = sum(a is not None and a == b for a, b in zip(ref_keys, pred_keys))
    return {
        "scope": "pitched, non-grace written attacks",
        "key_signature_grid": _metrics(matching_keys, known_prediction, known_reference),
        "part_identity": counts(identity),
        "section": counts(section_map),
        "bar_grid": _metrics(matched_bars, len(pred_grid), len(ref_grid)),
        "reference_excluded": {
            "grace": reference["grace_notes_excluded"],
            "unpitched": reference["unpitched_notes_excluded"],
        },
        "prediction_excluded": {
            "grace": prediction["grace_notes_excluded"],
            "unpitched": prediction["unpitched_notes_excluded"],
        },
    }


def check_review(review, reference_sha):
    """Require explicit human review, not a claim inferred from the prediction."""
    if review.get("format") != "classical-reference-review/1":
        raise ValueError("Missing reference review")
    if review.get("reference_sha256") != reference_sha:
        raise ValueError("Reference review names a different file")
    if review.get("comparison_mode") not in ("literal-written", "performance-unrolled"):
        raise ValueError("Declare literal or performance-unrolled comparison mode")
    required = (
        "concert_pitch",
        "printed_score_checked",
        "absolute_bars_checked",
        "repeat_traversal_checked",
        "part_identities_checked",
    )
    if not all(review.get("checks", {}).get(x) is True for x in required):
        raise ValueError("Reference review is incomplete")
    if not isinstance(review.get("notes"), str) or not review["notes"].strip():
        raise ValueError("Reference provenance and unresolved issues are required")


def prediction_identity(root, sealed, path, digest):
    """Derive the reading and numbered chair identities from the pre-grade submission."""
    frozen = json.loads(local(root, sealed["freeze_path"]).read_text())
    for name, folder in frozen["variants"].items():
        entry = sealed["variants"][name]
        if path != str(Path(folder) / "concert.musicxml") or entry["status"] != "success":
            continue
        if entry["files"].get(path) != digest.lower():
            break
        attempt = local(root, str(Path(folder) / "attempt.json"))
        if file_sha256(attempt) != entry["files"][str(attempt.relative_to(root))]:
            raise ValueError("Prediction metadata changed")
        mapping = json.loads(attempt.read_text()).get("chair_map", {})
        if not mapping:
            raise ValueError("Missing sealed chair assignments")
        roster = {key: Chair(**data) for key, data in mapping.items()}
        if len(set(roster.values())) != len(roster):
            raise ValueError("Prediction maps multiple parts onto one chair")
        return name, frozen["settings"]["primary_variant"], roster
    raise ValueError("Prediction is not a successful sealed concert score")


def verify_mapping(roster, mapping, review, digest):
    if review.get("mapping_sha256") != digest.lower():
        raise ValueError("Review does not identify this mapping")
    expected = {key: c.code for key, c in roster.items()}
    if expected != mapping["prediction_parts"]:
        raise ValueError("The grade cannot rename a numbered player")
    if any(mapping["sections"].get(c.code) != c.part.name for c in roster.values()):
        raise ValueError("The grade cannot change a predicted section")


def distinct_sources(args, sources):
    protected = {
        args.mapping_sha256.lower(),
        args.review_sha256.lower(),
        args.prediction_sha256.lower(),
    }
    for name in ("sample_sha256", "reference_sha256"):
        if hasattr(args, name):
            protected.add(getattr(args, name).lower())
    if protected.intersection(sources.values()):
        raise ValueError("The independent source cannot be an input derived for grading")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("seal", "prediction", "reference", "mapping", "review"):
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
    # Verify prediction membership before opening any reference or score mapping.
    variant, primary, roster = prediction_identity(root, sealed, a.prediction, a.prediction_sha256)
    private_reference = root / "runs/classical/private/reference"
    for name in ("reference", "mapping", "review"):
        if not local(root, getattr(a, name)).is_relative_to(private_reference):
            raise ValueError(
                "Reference, mapping, and review must stay in the private grading bundle"
            )
    if not local(root, a.output).is_relative_to(root / "outputs/classical"):
        raise ValueError("Grade must stay in the local outputs bundle")
    if local(root, a.output).exists():
        raise FileExistsError("Preserve previous grade")
    for name in ("prediction", "reference", "mapping", "review"):
        path = local(root, getattr(a, name))
        if file_sha256(path) != getattr(a, name + "_sha256").lower():
            raise ValueError(f"{name} digest mismatch")
    review = json.loads(local(root, a.review).read_text())
    check_review(review, a.reference_sha256.lower())
    if review["comparison_mode"] != a.comparison_mode:
        raise ValueError("Reference review and declared comparison mode differ")
    sources = review.get("source_digests")
    if not isinstance(sources, dict) or len(sources) < 2 or len(set(sources.values())) < 2:
        raise ValueError("Provide distinct digests for independent symbolic and printed sources")
    distinct_sources(a, sources)
    for path, want in sources.items():
        source = local(root, path)
        if not source.is_relative_to(private_reference) or file_sha256(source) != want:
            raise ValueError("Reference source missing, outside private bundle, or changed")
    mapping = json.loads(local(root, a.mapping).read_text())
    verify_mapping(roster, mapping, review, a.mapping_sha256)
    ref = inspect_xml(local(root, a.reference), mapping["reference_parts"])
    pred = inspect_xml(local(root, a.prediction), mapping["prediction_parts"])
    result = compare(ref, pred, mapping["sections"])
    result.update(
        variant=variant,
        primary_variant=primary,
        primary_protocol=variant == primary and a.comparison_mode == "literal-written",
        kind="exact written-note grade; no fitted alignment",
        seal_sha256=a.seal_sha256,
        prediction_sha256=a.prediction_sha256,
        reference_sha256=a.reference_sha256,
        review_sha256=a.review_sha256,
        mapping_sha256=a.mapping_sha256,
        reference_review=review,
    )
    with local(root, a.output).open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
