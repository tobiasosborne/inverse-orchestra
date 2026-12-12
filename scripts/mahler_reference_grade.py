"""Independent, exact note grader for locally held reference samples.

Neither this module nor its inputs are used by transcription. See
``docs/research/mahler-reference-grader.md`` for the JSON contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frac(value):
    return Fraction(str(value))


def resolve_parts(root, part_map):
    """Resolve explicit XML ID or unique part-name selectors, never guessing desks."""
    entries = [
        (p.get("id"), p.findtext("part-name")) for p in root.findall("./part-list/score-part")
    ]
    if len({ident for ident, _ in entries}) != len(entries):
        raise ValueError("duplicate MusicXML part ID")
    resolved = {}
    for selector, target in part_map.items():
        matches = [ident for ident, name in entries if selector == ident or selector == name]
        if len(matches) != 1:
            raise ValueError(f"part mapping not in prediction or ambiguous: {selector}")
        if matches[0] in resolved:
            raise ValueError(f"multiple selectors map MusicXML part {matches[0]}")
        resolved[matches[0]] = target
    ignored = [{"id": ident, "name": name} for ident, name in entries if ident not in resolved]
    return resolved, ignored


def read_musicxml(path, part_map):
    """Read concert-pitch, partwise MusicXML; join sound-continuing ties.

    ``part_map`` maps XML IDs or unique part names to scoring sections; multiple source
    parts may map to the same section without removing duplicate notes.
    Measure *ordinal* is the absolute bar index, starting at one for the
    first physical measure, including any pickup; printed labels are ignored.
    """
    root = ET.parse(path).getroot()
    if root.tag != "score-partwise":
        raise ValueError("only uncompressed, unnamespaced score-partwise MusicXML is supported")
    names = {p.get("id"): p.findtext("part-name") for p in root.findall("./part-list/score-part")}
    resolved, _ = resolve_parts(root, part_map)
    events, meters = [], {}
    for part in root.findall("part"):
        ident = part.get("id")
        name = names.get(ident)
        if ident not in resolved:
            continue
        label = resolved[ident]
        div = None
        meter = None
        pending = {}
        previous_extent = None
        measures = part.findall("measure")
        for index, measure in enumerate(measures, 1):
            cursor, last_onset, extent = Fraction(0), None, Fraction(0)
            for child in measure:
                if child.tag == "attributes":
                    if child.findtext("divisions"):
                        div = int(child.findtext("divisions"))
                        if div <= 0:
                            raise ValueError("divisions must be positive")
                    tr = child.find("transpose")
                    if tr is not None and any(
                        int(tr.findtext(k, "0")) for k in ("chromatic", "diatonic", "octave-change")
                    ):
                        raise ValueError(
                            "transposing XML is unsupported; supply concert-pitch MusicXML"
                        )
                    time = child.find("time")
                    if time is not None:
                        beats, beat_type = time.findtext("beats"), time.findtext("beat-type")
                        if beats is None or beat_type is None or not beats.isdecimal():
                            raise ValueError("unsupported time signature")
                        meter = (int(beats), int(beat_type))
                elif child.tag in ("backup", "forward"):
                    if div is None:
                        raise ValueError("missing divisions")
                    movement = Fraction(int(child.findtext("duration")), div)
                    cursor += movement if child.tag == "forward" else -movement
                    extent = max(extent, cursor)
                    if cursor < 0:
                        raise ValueError("MusicXML backup before measure start")
                elif child.tag == "note":
                    if child.find("grace") is not None:
                        continue
                    if div is None:
                        raise ValueError("missing divisions")
                    length = Fraction(int(child.findtext("duration", "0")), div)
                    if length <= 0:
                        raise ValueError("non-grace note must have positive duration")
                    chord = child.find("chord") is not None
                    onset = last_onset if chord else cursor
                    if onset is None:
                        raise ValueError("chord without previous note")
                    if not chord:
                        last_onset = onset
                        cursor += length
                    extent = max(extent, onset + length)
                    pitch = child.find("pitch")
                    if pitch is None:
                        continue
                    step = pitch.findtext("step")
                    alter = frac(pitch.findtext("alter", "0"))
                    octave = int(pitch.findtext("octave"))
                    if step not in "CDEFGAB" or alter.denominator != 1:
                        raise ValueError("unsupported pitch spelling")
                    midi = (
                        12 * (octave + 1)
                        + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[step]
                        + int(alter)
                    )
                    key = (
                        child.findtext("voice", "1"),
                        child.findtext("staff", "1"),
                        step,
                        alter,
                        octave,
                    )
                    ties = {e.get("type") for e in child.findall("tie")}
                    if "stop" in ties:
                        if key not in pending:
                            raise ValueError(f"orphan tie stop at part {name}, bar {index}")
                        event, last_bar, last_end = pending[key]
                        contiguous = (last_bar == index and last_end == onset) or (
                            last_bar == index - 1 and onset == 0 and last_end == previous_extent
                        )
                        if not contiguous:
                            raise ValueError(f"noncontiguous tie at part {name}, bar {index}")
                        event["duration"] += length
                    else:
                        event = {
                            "part": label,
                            "bar": index,
                            "offset": onset,
                            "duration": length,
                            "pitch": midi,
                            "spelling": (step, int(alter), octave),
                        }
                        events.append(event)
                    if "start" in ties:
                        if "stop" not in ties and key in pending:
                            raise ValueError(
                                f"ambiguous overlapping tie at part {name}, bar {index}"
                            )
                        pending[key] = (event, index, onset + length)
                    elif "stop" in ties:
                        del pending[key]
            if meter is None:
                raise ValueError(f"missing meter in {name} bar {index}")
            existing = meters.get((label, index))
            if existing is not None and existing != meter:
                raise ValueError("conflicting meters in mapped parts")
            meters[label, index] = meter
            previous_extent = extent
        if pending:
            raise ValueError(f"unclosed ties in {name}")
    return events, meters


def project_reference(reference, section_map):
    """Project complete source-part cells to sections, preserving multiplicity.

    All source parts mapping to one section must be covered at every included
    bar for that section; missing is not silently interpreted as a rest.
    """
    sources = {c["part"] for c in reference["coverage"]}
    if set(section_map) != sources:
        raise ValueError("projection must explicitly map every covered source part")
    source_groups = defaultdict(set)
    cells = defaultdict(dict)
    for source, target in section_map.items():
        source_groups[target].add(source)
    for cell in reference["coverage"]:
        source, bar = cell["part"], int(cell["bar"])
        target = section_map[source]
        if source in cells[target, bar]:
            raise ValueError("duplicate source coverage cell")
        cells[target, bar][source] = tuple(cell["meter"])
    coverage = []
    for (target, bar), members in sorted(cells.items()):
        if set(members) != source_groups[target]:
            raise ValueError(f"incomplete section coverage: {target}, bar {bar}")
        if len(set(members.values())) != 1:
            raise ValueError("inconsistent meters in projected section")
        coverage.append({"part": target, "bar": bar, "meter": list(next(iter(members.values())))})
    source_cells = {(cell["part"], int(cell["bar"])) for cell in reference["coverage"]}
    for event in reference["events"]:
        if (event["part"], int(event["bar"])) not in source_cells:
            raise ValueError("reference event outside covered source cells")
    events = [{**event, "part": section_map[event["part"]]} for event in reference["events"]]
    return {**reference, "coverage": coverage, "events": events}


def score(predicted, meters, reference):
    """Score explicit complete part/bar cells; no alignment or remapping is fitted."""
    coverage = {}
    for cell in reference["coverage"]:
        k = (cell["part"], int(cell["bar"]))
        if k in coverage:
            raise ValueError(f"duplicate coverage cell {k}")
        coverage[k] = tuple(cell["meter"])
    if not coverage:
        raise ValueError("empty coverage")
    ref = []
    for e in reference["events"]:
        event = {
            "part": e["part"],
            "bar": int(e["bar"]),
            "offset": frac(e["offset"]),
            "duration": frac(e["duration"]),
            "pitch": int(e["pitch"]),
            "spelling": (e["step"], int(e["alter"]), int(e["octave"])),
        }
        if (event["part"], event["bar"]) not in coverage:
            raise ValueError("reference event outside covered cells")
        if event["offset"] < 0 or event["duration"] <= 0:
            raise ValueError("invalid reference timing")
        expected = (
            12 * (event["spelling"][2] + 1)
            + {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[event["spelling"][0]]
            + event["spelling"][1]
        )
        if expected != event["pitch"]:
            raise ValueError("reference spelling and sounding pitch disagree")
        ref.append(event)
    pred = [e for e in predicted if (e["part"], e["bar"]) in coverage]

    def compare(ref_items, pred_items, fields):
        def key(e):
            return tuple(e[f] for f in fields)

        a, b = Counter(map(key, ref_items)), Counter(map(key, pred_items))
        tp = sum((a & b).values())
        nr, np = sum(a.values()), sum(b.values())
        return {
            "matched": tp,
            "reference": nr,
            "predicted": np,
            "precision": tp / np if np else None,
            "recall": tp / nr if nr else None,
            "f1": 2 * tp / (nr + np) if nr + np else None,
        }

    onset = ("part", "bar", "offset", "pitch")
    exact = onset + ("duration", "spelling")
    exact_meter = [
        e for e in pred if meters.get((e["part"], e["bar"])) == coverage[e["part"], e["bar"]]
    ]
    by_part = {}
    for part in sorted({p for p, _ in coverage}):
        by_part[part] = compare(
            [e for e in ref if e["part"] == part],
            [e for e in exact_meter if e["part"] == part],
            exact,
        )
        # Wrong-meter events remain false positives in the precision denominator.
        by_part[part]["predicted"] = sum(e["part"] == part for e in pred)
        n = by_part[part]["predicted"]
        t = by_part[part]["matched"]
        r = by_part[part]["reference"]
        by_part[part].update(precision=t / n if n else None, f1=2 * t / (r + n) if r + n else None)
    written = compare(ref, exact_meter, exact)
    n, t, r = len(pred), written["matched"], len(ref)
    written.update(
        predicted=n, precision=t / n if n else None, f1=2 * t / (r + n) if r + n else None
    )
    by_bar = {}
    for bar in sorted({b for _, b in coverage}):
        rr = [e for e in ref if e["bar"] == bar]
        pp = [e for e in pred if e["bar"] == bar]
        eligible = [e for e in exact_meter if e["bar"] == bar]
        item = compare(rr, eligible, exact)
        n, t, r = len(pp), item["matched"], len(rr)
        item.update(
            predicted=n, precision=t / n if n else None, f1=2 * t / (r + n) if r + n else None
        )
        by_bar[str(bar)] = item
    return {
        "covered_part_bars": len(coverage),
        "meter_correct_part_bars": sum(meters.get(k) == v for k, v in coverage.items()),
        "pitch_onset": compare(ref, pred, onset),
        "exact_written": written,
        "by_part": by_part,
        "by_bar": by_bar,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction", required=True)
    p.add_argument("--prediction-sha256", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--mapping", help="JSON with prediction_part_map and optional reference_section_map"
    )
    p.add_argument("--mapping-sha256", help="required when --mapping is present")
    a = p.parse_args()
    for path, want in ((a.prediction, a.prediction_sha256), (a.reference, a.reference_sha256)):
        if digest(path) != want.lower():
            raise ValueError(f"SHA-256 mismatch: {path}")
    reference = json.loads(Path(a.reference).read_text())
    if bool(a.mapping) != bool(a.mapping_sha256):
        raise ValueError("mapping and mapping SHA-256 must be supplied together")
    mapping = {}
    if a.mapping:
        if digest(a.mapping) != a.mapping_sha256.lower():
            raise ValueError("SHA-256 mismatch: mapping")
        mapping = json.loads(Path(a.mapping).read_text())
        if "reference_section_map" in mapping:
            reference = project_reference(reference, mapping["reference_section_map"])
    part_map = mapping.get("prediction_part_map", reference.get("prediction_part_map", {}))
    events, meters = read_musicxml(a.prediction, part_map)
    result = score(events, meters, reference)
    _, ignored = resolve_parts(ET.parse(a.prediction).getroot(), part_map)
    result.update(
        ignored_prediction_parts=ignored,
        prediction_sha256=a.prediction_sha256,
        reference_sha256=a.reference_sha256,
        alignment="absolute ordinal bar; no fitted alignment",
        mapping_sha256=a.mapping_sha256,
        covered_parts_without_prediction=sorted(
            {c["part"] for c in reference["coverage"]} - set(part_map.values())
        ),
    )
    out = Path(a.output)
    with out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
