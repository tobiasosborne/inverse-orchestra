"""Read and grade exact written events in already exposed Beethoven excerpts."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

from orchestra.parts import PARTS, REF_NAMES

BSED = Path("data/bsed/BSED_1.0")
PartMap = Mapping[str, tuple[int, int | None]]
Meter = tuple[int, int]
STEPS = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
ALIASES = REF_NAMES | {
    "Piccolo Flute": 16,
    "Trombone alto": 6,
    "Trombone tenor": 6,
    "Trombone bass": 6,
}
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}


@dataclass(frozen=True)
class Measure:
    label: str
    meter: Meter
    start: Fraction
    length: Fraction
    offset: Fraction


@dataclass(frozen=True)
class WrittenNote:
    pitch: Fraction
    section: int
    desk: int | None
    bar: int
    meter: Meter
    position: Fraction
    duration: Fraction
    elapsed: Fraction
    part_id: str


@dataclass(frozen=True)
class WrittenScore:
    notes: tuple[WrittenNote, ...]
    measures: tuple[Measure, ...]
    parts: PartMap
    part_names: Mapping[str, str]
    diagnostics: Mapping[str, int]


@dataclass(frozen=True)
class _Segment:
    note: WrittenNote
    voice: str
    staff: str
    tie_in: bool
    tie_out: bool


@dataclass(frozen=True)
class _MeasureContent:
    label: str
    implicit: bool
    meter: Meter
    extent: Fraction
    segments: list[_Segment]


def _tree(path):
    path = Path(path)
    if path.suffix.lower() == ".mxl":
        with ZipFile(path) as archive:
            container = ET.fromstring(archive.read("META-INF/container.xml"))
            target = next(
                x.attrib["full-path"]
                for x in container.iter()
                if x.tag.split("}")[-1] == "rootfile"
            )
            root = ET.fromstring(archive.read(target))
    else:
        root = ET.parse(path).getroot()
    for element in root.iter():
        element.tag = element.tag.split("}")[-1]
    if root.tag != "score-partwise":
        raise ValueError(f"Expected score-partwise MusicXML in {path}")
    return root


def _section_and_desk(name):
    family = next(
        (
            p
            for p in sorted(ALIASES, key=len, reverse=True)
            if name == p or name.startswith(p + " ")
        ),
        None,
    )
    if family is None:
        raise ValueError(f"Provide a part_map for MusicXML part {name!r}")
    tokens = name[len(family) :].split()
    desk = None
    if tokens and re.fullmatch(r"[1-9][0-9]*|I|II|III|IV|V", tokens[0]):
        desk = int(tokens[0]) if tokens[0].isdigit() else ROMAN[tokens[0]]
    return ALIASES[family], desk


def _infer_parts(names):
    guesses = {key: _section_and_desk(name) for key, name in names.items()}
    used = defaultdict(set)
    for section, desk in guesses.values():
        if desk is not None:
            if desk in used[section]:
                raise ValueError("Two MusicXML parts have the same section and desk label")
            used[section].add(desk)
    for key, (section, desk) in guesses.items():
        if desk is None:
            desk = 1
            while desk in used[section]:
                desk += 1
            guesses[key] = section, desk
            used[section].add(desk)
    return guesses


def _meter(el):
    beats = el.findall("beats")
    units = el.findall("beat-type")
    if len(beats) != 1 or len(units) != 1 or not beats[0].text.isdigit():
        raise ValueError("Expected a simple or compound MusicXML time signature")
    result = int(beats[0].text), int(units[0].text)
    if min(result) <= 0:
        raise ValueError("Nonpositive MusicXML time signature")
    return result


def _nominal(meter):
    return Fraction(4 * meter[0], meter[1])


def _duration(el, divisions):
    if divisions is None:
        raise ValueError("MusicXML duration precedes divisions")
    return Fraction(el.findtext("duration")) / divisions


def _transposition(el):
    if el.find("double") is not None:
        raise ValueError("MusicXML <transpose><double/> requires an explicit concert score")
    return Fraction(el.findtext("chromatic", "0")) + 12 * int(el.findtext("octave-change", "0"))


def _pitch(el, transposition):
    return (
        12 * (int(el.findtext("octave")) + 1)
        + STEPS[el.findtext("step")]
        + Fraction(el.findtext("alter", "0"))
        + transposition
    )


def _segments(measure, state, identity, part_id, bar, diagnostics, concert_pitch):
    cursor = extent = chord_at = Fraction(0)
    segments = []
    for el in measure:
        if el.tag == "attributes":
            divis = el.findtext("divisions")
            if divis is not None:
                state["divisions"] = Fraction(divis)
                if state["divisions"] <= 0:
                    raise ValueError("Nonpositive MusicXML divisions")
            for signature in el.findall("time"):
                meter = _meter(signature)
                if cursor and state["meter"] != meter:
                    raise ValueError("MusicXML meter changes inside a measure")
                if signature.get("number") not in (None, "1") and meter != state["meter"]:
                    raise ValueError("Different simultaneous MusicXML meters")
                state["meter"] = meter
            if not concert_pitch:
                for transpose in el.findall("transpose"):
                    state["transpose"][transpose.get("number")] = _transposition(transpose)
        elif el.tag in ("backup", "forward"):
            amount = _duration(el, state["divisions"])
            cursor += amount if el.tag == "forward" else -amount
        elif el.tag == "note":
            if el.find("grace") is not None:
                diagnostics["grace_notes"] += 1
                continue
            duration = _duration(el, state["divisions"])
            if duration <= 0:
                raise ValueError("Nonpositive MusicXML note duration")
            if el.find("chord") is None:
                chord_at = cursor
                cursor += duration
            pitch = el.find("pitch")
            if pitch is not None:
                voice, staff = el.findtext("voice", "1"), el.findtext("staff", "1")
                transpose = state["transpose"].get(staff, state["transpose"].get(None, 0))
                ties = el.findall("tie") or el.findall("notations/tied")
                kinds = {t.get("type") for t in ties}
                note = WrittenNote(
                    _pitch(pitch, transpose),
                    *identity,
                    bar,
                    state["meter"],
                    chord_at,
                    duration,
                    chord_at,
                    part_id,
                )
                diagnostics["pitched_segments"] += 1
                segments.append(
                    _Segment(
                        note,
                        voice,
                        staff,
                        bool(kinds & {"stop", "continue"}),
                        bool(kinds & {"start", "continue"}),
                    )
                )
                extent = max(extent, chord_at + duration)
            elif el.find("unpitched") is not None:
                diagnostics["unpitched_notes"] += 1
        if cursor < 0:
            raise ValueError(f"Negative MusicXML position in {part_id}, bar {bar}")
        extent = max(extent, cursor)
    if state["meter"] is None:
        raise ValueError(f"Missing time signature in {part_id}, bar {bar}")
    return segments, extent, state["meter"]


def _span(label, implicit, bar, extent, meter, first_bar_offset):
    nominal = _nominal(meter)
    if extent > nominal:
        raise ValueError(f"MusicXML measure {label} is longer than its meter")
    offset = Fraction(0)
    length = nominal
    if implicit and extent:
        length = extent
        if bar == 0:
            offset = nominal - extent
    if bar == 0 and first_bar_offset is not None:
        offset = Fraction(first_bar_offset)
        length = nominal - offset
        if not 0 <= offset < nominal or extent > length:
            raise ValueError("Opening MusicXML content does not fit the specified first bar offset")
    return length, offset


def _read_part(part, identity, concert_pitch, diagnostics):
    state = {"meter": None, "divisions": None, "transpose": {}}
    key = part.attrib["id"]
    for bar, measure in enumerate(part.findall("measure")):
        segments, extent, meter = _segments(
            measure, state, identity, key, bar, diagnostics, concert_pitch
        )
        yield _MeasureContent(
            measure.get("number", ""), measure.get("implicit") == "yes", meter, extent, segments
        )


def _measure_grid(parts, first_bar_offset):
    if parts and any(len(p) != len(parts[0]) for p in parts):
        raise ValueError("MusicXML parts contain different numbers of measures")
    start = Fraction(0)
    for bar, entries in enumerate(zip(*parts)):
        first = entries[0]
        if any(m.meter != first.meter for m in entries):
            raise ValueError(f"MusicXML parts differ in meter at bar {bar}")
        extent = max(m.extent for m in entries)
        implicit = any(m.implicit for m in entries)
        length, offset = _span(first.label, implicit, bar, extent, first.meter, first_bar_offset)
        yield Measure(first.label, first.meter, start, length, offset)
        start += length


def _positioned_segments(part, measures):
    for content, measure in zip(part, measures, strict=True):
        for segment in content.segments:
            note = replace(
                segment.note,
                position=segment.note.position + measure.offset,
                elapsed=segment.note.elapsed + measure.start,
            )
            yield replace(segment, note=note)


def _join_ties(segments, diagnostics):
    waiting = defaultdict(list)
    notes = []
    for seg in sorted(segments, key=lambda x: (x.note.elapsed, x.voice, x.staff)):
        note = seg.note
        key = seg.voice, note.pitch, note.elapsed
        choices = waiting[key] if seg.tie_in else []
        same_staff = [a for a in choices if a[0] == seg.staff]
        if same_staff or len(choices) == 1:
            choice = (same_staff or choices)[0]
            choices.remove(choice)
            _, index = choice
            note = replace(notes[index], duration=notes[index].duration + note.duration)
            notes[index] = note
            diagnostics["joined_ties"] += 1
        else:
            diagnostics["unmatched_tie_stops"] += int(seg.tie_in)
            index = len(notes)
            notes.append(note)
        if seg.tie_out:
            waiting[(seg.voice, note.pitch, note.elapsed + note.duration)].append(
                (seg.staff, index)
            )
    diagnostics["unmatched_tie_starts"] += sum(map(len, waiting.values()))
    return notes


def read_musicxml(
    path,
    part_map: PartMap | None = None,
    *,
    concert_pitch=True,
    first_bar_offset: Fraction | None = None,
) -> WrittenScore:
    """Interpret a partwise score in document order without expanding repeats.

    Pass concert_pitch=False to apply the MusicXML chromatic and octave
    transposition. An implicit opening fragment is right-aligned in its meter.
    Supply first_bar_offset in quarters if the opening fragment has no implicit
    mark and leading beat positions were omitted from the file.
    """
    root = _tree(path)
    part_elements = root.findall("part")
    part_ids = [p.attrib["id"] for p in part_elements]
    if len(set(part_ids)) != len(part_ids):
        raise ValueError("Duplicate MusicXML part ID")
    roster = {
        p.attrib["id"]: p.findtext("part-name", "") for p in root.findall("part-list/score-part")
    }
    names = {p: roster.get(p, "") for p in part_ids}
    mapping = _infer_parts(names) if part_map is None else dict(part_map)
    if set(mapping) != set(part_ids):
        raise ValueError(f"Part map IDs must match MusicXML part IDs: {part_ids}")
    for section, desk in mapping.values():
        if not 0 <= section < len(PARTS) or desk is not None and desk < 1:
            raise ValueError("Part map requires a valid section and positive desk or None")
    diagnostics = Counter()
    parts = [
        list(_read_part(p, mapping[p.attrib["id"]], concert_pitch, diagnostics))
        for p in part_elements
    ]
    measures = tuple(_measure_grid(parts, first_bar_offset))
    notes = tuple(
        n for p in parts for n in _join_ties(_positioned_segments(p, measures), diagnostics)
    )
    return WrittenScore(notes, measures, mapping, names, dict(diagnostics))


def reference_path(excerpt_id, root=BSED, *, directory="MusicXML_sounding_pitch"):
    if isinstance(excerpt_id, str) and excerpt_id.isdigit():
        excerpt_id = int(excerpt_id)
    if isinstance(excerpt_id, int):
        excerpt_id = f"BSED-{excerpt_id:02d}"
    key = re.fullmatch(r"BSED-(0[1-9]|1[0-9]|20)(?:_.*)?", excerpt_id)
    if key is None:
        raise ValueError(f"Expected a BSED excerpt ID, received {excerpt_id!r}")
    matches = list((Path(root) / "01_ScoreData" / directory).glob(f"BSED-{key[1]}_*"))
    if len(matches) != 1:
        raise ValueError(f"Found {len(matches)} {directory} references for {excerpt_id}")
    return matches[0]


def load_reference(excerpt_id, root=BSED) -> WrittenScore:
    # The sounding edition retains octave transposition for contrabass,
    # piccolo and contrabassoon. Apply it as declared in the file.
    return read_musicxml(reference_path(excerpt_id, root), concert_pitch=False)


def tally(correct, predicted, reference):
    return {
        "correct": correct,
        "predicted": predicted,
        "reference": reference,
        "precision": correct / max(predicted, 1),
        "recall": correct / max(reference, 1),
        "f1": 2 * correct / max(predicted + reference, 1),
    }


def _counts(predicted, reference, key):
    common = Counter(map(key, predicted)) & Counter(map(key, reference))
    return tally(common.total(), len(predicted), len(reference))


def _local(note):
    return note.pitch, note.section, note.meter, note.position, note.duration


def _absolute(note):
    return (*_local(note), note.bar)


def grade_written(prediction: WrittenScore, reference: WrittenScore):
    """Compare exact multisets and never estimate a bar or onset alignment."""
    # Give a section-only prediction a known desk identity only when the
    # reference has one staff for the section across the entire excerpt.
    ref_desks = defaultdict(set)
    for section, desk in reference.parts.values():
        ref_desks[section].add(desk)
    sole_desk = {
        section: next(iter(desks)) for section, desks in ref_desks.items() if len(desks) == 1
    }

    def desk_key(note):
        desk = sole_desk.get(note.section) if note.desk is None else note.desk
        return (*_absolute(note), desk)

    def multiple(score):
        return [n for n in score.notes if len(ref_desks.get(n.section, ())) > 1]

    def measure_key(m):
        return m.meter, m.start, m.length, m.offset

    bars = zip(prediction.measures, reference.measures)
    return {
        "section_local": _counts(prediction.notes, reference.notes, _local),
        "section_absolute": _counts(prediction.notes, reference.notes, _absolute),
        "desk_absolute": _counts(prediction.notes, reference.notes, desk_key),
        "multi_desk_absolute": _counts(multiple(prediction), multiple(reference), desk_key),
        "bar_grid": tally(
            sum(measure_key(a) == measure_key(b) for a, b in bars),
            len(prediction.measures),
            len(reference.measures),
        ),
        "prediction_diagnostics": prediction.diagnostics,
        "reference_diagnostics": reference.diagnostics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("excerpt")
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--root", type=Path, default=BSED)
    parser.add_argument(
        "--part-map", type=Path, help="JSON map from MusicXML part IDs to [section, desk]"
    )
    parser.add_argument("--transposed", action="store_true")
    parser.add_argument("--first-bar-offset", type=Fraction)
    args = parser.parse_args()
    part_map = json.loads(args.part_map.read_text()) if args.part_map else None
    prediction = read_musicxml(
        args.prediction,
        part_map,
        concert_pitch=not args.transposed,
        first_bar_offset=args.first_bar_offset,
    )
    print(json.dumps(grade_written(prediction, load_reference(args.excerpt, args.root)), indent=2))


if __name__ == "__main__":
    main()
