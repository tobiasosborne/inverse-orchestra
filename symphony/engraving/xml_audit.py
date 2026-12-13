"""Re-read score-partwise notes, attributes, and ties from the delivered XML."""

import xml.etree.ElementTree as ET
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import isclose, isfinite

from orchestra.parts import PERC
from symphony.expression import validate_expression
from symphony.expression.plan import LEVELS, WEDGES
from symphony.score import PPQ

from ._audit import compare, require
from .pitch import check_transpositions, part_clef, part_id, part_name, transposition

_PITCHES = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11), strict=True))
_NOTE_VALUES = {
    "whole": Fraction(4),
    "half": Fraction(2),
    "quarter": Fraction(1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
}
_CLEFS = {
    "treble": ("G", "2"),
    "bass": ("F", "4"),
    "alto": ("C", "3"),
    "percussion": ("percussion", None),
}


@dataclass(frozen=True)
class _Head:
    start: Fraction
    duration: Fraction
    voice: int
    tuplet: bool
    pitched: bool


@dataclass(frozen=True)
class _Beginning:
    bar: int
    offset: Fraction
    at: Fraction
    end: Fraction
    spelling: tuple | None
    detached: bool


def _flags(note, original, drawn, context):
    a = tuple(item.get("type") for item in note.findall(original))
    b = tuple(item.get("type") for item in note.findall(drawn))
    require(
        len(a) == len(b) == len(set(a)) and set(a) == set(b) <= {"start", "stop"},
        f"Wrong ties in {context}",
    )
    return a


def _read_duration(note, divisions, context):
    duration = Fraction(note.findtext("duration")) / divisions
    require(duration > 0, f"Empty duration in {context}")
    return duration


def _read_note_value(note, duration, context):
    nt = note.findtext("type")
    require(nt in _NOTE_VALUES, f"Unknown note type {nt} in {context}")
    dots = len(note.findall("dot"))
    value = _NOTE_VALUES[nt] * (2 - Fraction(1, 2**dots))
    actual = note.findtext("time-modification/actual-notes")
    normal = note.findtext("time-modification/normal-notes")
    triplet = (actual, normal) == ("3", "2")
    require(triplet or (actual, normal) == (None, None), f"Invalid tuplet ratio in {context}")
    require(
        value * (Fraction(2, 3) if triplet else 1) == duration, f"Inexact note value in {context}"
    )
    return triplet


def _note_pitch(note, state, instruments, context):
    pitch = note.find("pitch")
    if pitch is None:
        inst = note.find("instrument")
        instrument = inst.get("id") if inst is not None else None
        require(
            state.clef == ("percussion", None)
            and note.find("unpitched") is not None
            and instrument in instruments,
            f"Missing percussion key in {context}",
        )
        return instruments[instrument], None

    require(state.clef != ("percussion", None), f"Pitched head in unpitched staff {context}")
    step = pitch.findtext("step")
    alter = int(pitch.findtext("alter", "0"))
    octave = int(pitch.findtext("octave"))
    require(
        step in _PITCHES and 0 <= octave <= 9 and abs(alter) <= 2, f"Invalid pitch in {context}"
    )
    _, semitones, octaves = state.interval
    return (octave + 1 + octaves) * 12 + _PITCHES[step] + alter + semitones, (step, alter, octave)


class _State:
    """Persistent attributes of a single part."""

    def __init__(self):
        self.divisions = 0
        self.meter = self.key = self.clef = None
        self.interval = (0, 0, 0)

    def read(self, elem, context):
        require(elem.findtext("staves", "1") == "1", f"Unexpected additional staves in {context}")
        text = elem.findtext("divisions")
        if text is not None:
            self.divisions = Fraction(text)
        key = elem.find("key")
        if key is not None:
            self.key = int(key.findtext("fifths")), key.findtext("mode")
        time = elem.find("time")
        if time is not None:
            self.meter = int(time.findtext("beats")), int(time.findtext("beat-type"))
        clef = elem.find("clef")
        if clef is not None:
            self.clef = clef.findtext("sign"), clef.findtext("line")
            require(int(clef.findtext("clef-octave-change", "0")) == 0, f"Octave clef in {context}")
        transpose = elem.find("transpose")
        if transpose is not None:
            require(transpose.find("double") is None, f"Octave doubling in {context}")
            self.interval = tuple(
                int(transpose.findtext(tag, "0"))
                for tag in ("diatonic", "chromatic", "octave-change")
            )


class _PartReader:
    def __init__(self, code, instruments):
        self.code = code
        self.instruments = instruments
        self.state = _State()
        self.pending = {}
        self.ledger = Counter()
        self.tempo = {}
        self.dynamics = Counter()
        self.hairpins = Counter()
        self.pending_wedges = {}
        self.rest_runs = {}
        self.empty = set()
        self.start = Fraction(0)
        self.segments = 0

    def _attack(self, elem, head, bar_index, context):
        pitch, spelling = _note_pitch(elem, self.state, self.instruments, context)
        key = head.voice, pitch
        at = self.start + head.start
        end = at + head.duration
        flags = _flags(elem, "tie", "notations/tied", context)
        detached = elem.find("notations/articulations/staccato") is not None
        if "stop" in flags:
            require(key in self.pending, f"Tie without an attack in {context}")
            begin = self.pending.pop(key)
            require(begin.end == at and begin.spelling == spelling, f"Broken tie in {context}")
            require(not detached, f"Attack articulation on a continuation in {context}")
        else:
            require(key not in self.pending, f"Missing tie stop in {context}")
            begin = _Beginning(bar_index, head.start, at, end, spelling, detached)
        if "start" in flags:
            self.pending[key] = _Beginning(
                begin.bar, begin.offset, begin.at, end, begin.spelling, begin.detached
            )
        else:
            self.ledger[
                self.code,
                head.voice,
                begin.bar,
                begin.offset,
                end - begin.at,
                pitch,
                begin.spelling,
                begin.detached,
            ] += 1
        self.segments += 1

    def _tempo(self, elem, cursor, context):
        require(elem.get("dynamics") is None, f"Unexpected playback dynamics in {context}")
        rate = elem.get("tempo")
        if rate is None:
            return
        rate = float(rate)
        offset = Fraction(elem.findtext("offset", "0")) / self.state.divisions
        position = self.start + cursor + offset
        require(
            isfinite(rate) and rate > 0 and position not in self.tempo,
            f"Invalid tempo in {context}",
        )
        self.tempo[position] = rate

    def _direction(self, elem, cursor, length, context):
        require(elem.find("sound") is None, f"Unsupported direction sound in {context}")
        editorial = [
            item
            for group in elem.findall("direction-type")
            for item in group
            if item.tag in ("dynamics", "wedge")
        ]
        if not editorial:
            return
        require(self.state.divisions > 0, f"Missing divisions in {context}")
        tick = cursor + Fraction(elem.findtext("offset", "0")) / self.state.divisions
        require(
            0 <= tick < length
            and elem.get("placement") == "below"
            and elem.findtext("staff", "1") == "1"
            and elem.find("voice") is None,
            f"Wrong expressive direction position in {context}",
        )
        position = self.start + tick
        for item in editorial:
            if item.tag == "dynamics":
                require(
                    len(item) == 1 and item[0].tag in LEVELS and item.get("enclosure") == "bracket",
                    f"Malformed editorial dynamic in {context}",
                )
                self.dynamics[position, item[0].tag] += 1
            else:
                marker = item.get("number", "1")
                kind = item.get("type")
                if kind in WEDGES:
                    require(
                        marker not in self.pending_wedges,
                        f"Overlapping editorial wedges in {context}",
                    )
                    self.pending_wedges[marker] = position, kind
                else:
                    require(
                        kind == "stop" and marker in self.pending_wedges,
                        f"Unexpected editorial wedge stop in {context}",
                    )
                    start, direction = self.pending_wedges.pop(marker)
                    require(start < position, f"Non-monotonic editorial wedge in {context}")
                    self.hairpins[start, position, direction] += 1

    def measure(self, measure, index, length):
        context = f"{self.code} measure {measure.get('number')}"
        cursor = Fraction(0)
        head = None
        voice = None
        seen_voices = set()
        tuplet_open = False
        whole_rest = False
        event_count = 0
        final_barline = False
        for elem in measure:
            if elem.tag == "attributes":
                require(event_count == 0, f"Mid-measure attributes in {context}")
                self.state.read(elem, context)
                multirest = elem.findtext("measure-style/multiple-rest")
                if multirest is not None:
                    self.rest_runs[index] = int(multirest)
            elif elem.tag == "sound":
                self._tempo(elem, cursor, context)
            elif elem.tag == "direction":
                self._direction(elem, cursor, length, context)
            elif elem.tag == "barline":
                final_barline |= elem.findtext("bar-style") == "light-heavy"
            elif elem.tag == "backup":
                rewind = _read_duration(elem, self.state.divisions, context)
                require(cursor == rewind == length and not tuplet_open, f"Bad backup in {context}")
                cursor, voice, head = Fraction(0), None, None
            elif elem.tag == "forward":
                require(self.state.divisions > 0, f"Missing divisions in {context}")
                cursor += _read_duration(elem, self.state.divisions, context)
                head = None
            else:
                require(elem.tag == "note", f"Unexpected {elem.tag} in {context}")
                require(elem.find("grace") is None, f"Unexpected grace in {context}")
                require(
                    elem.find("notations/dynamics") is None, f"Unexpected note dynamic in {context}"
                )
                require(elem.findtext("staff", "1") == "1", f"Wrong staff in {context}")
                require(self.state.divisions > 0, f"Missing divisions in {context}")
                duration = _read_duration(elem, self.state.divisions, context)
                lane = int(elem.findtext("voice"))
                require(lane > 0, f"Invalid voice in {context}")
                if voice is None:
                    require(lane not in seen_voices, f"Duplicated voice {lane} in {context}")
                    seen_voices.add(lane)
                    voice = lane
                require(lane == voice, f"Voice changed without a backup in {context}")
                rest = elem.find("rest")
                require(
                    sum(elem.find(kind) is not None for kind in ("rest", "pitch", "unpitched"))
                    == 1,
                    f"Ambiguous note type in {context}",
                )
                complete = rest is not None and rest.get("measure") == "yes"
                if complete:
                    require(cursor == 0 and duration == length, f"Bad measure rest in {context}")
                triplet = False if complete else _read_note_value(elem, duration, context)
                if elem.find("chord") is not None:
                    require(
                        rest is None
                        and head is not None
                        and head.pitched
                        and head.duration == duration
                        and head.tuplet == triplet,
                        f"Bad chord in {context}",
                    )
                else:
                    head = _Head(cursor, duration, lane, triplet, rest is None)
                    cursor += duration
                    types = [item.get("type") for item in elem.findall("notations/tuplet")]
                    require(
                        types in ([], ["start"], ["stop"], ["start", "stop"]),
                        f"Bad tuplet flags in {context}",
                    )
                    if "start" in types:
                        require(not tuplet_open, f"Nested tuplet in {context}")
                        tuplet_open = True
                    require(
                        triplet == tuplet_open, f"Orphan tuplet duration or bracket in {context}"
                    )
                    if "stop" in types:
                        tuplet_open = False
                require(cursor <= length, f"Measure overrun in {context}")
                if rest is None:
                    self._attack(elem, head, index, context)
                else:
                    require(
                        not elem.findall("tie") and not elem.findall("notations/tied"),
                        f"Tied rest in {context}",
                    )
                whole_rest |= complete
                event_count += 1
        require(cursor == length and not tuplet_open, f"Incomplete measure {context}")
        if whole_rest:
            require(event_count == 1, f"Measure rest shares a measure with notes in {context}")
            self.empty.add(index)
        self.start += cursor
        return final_barline


def _expected_ledgers(score, chairs, written, overrides):
    starts = [bar.start for bar in score.bars]
    ledgers = {part_id(chair): Counter() for chair in chairs}
    activity = {part_id(chair): set() for chair in chairs}
    for note, attack in score.rows():
        code = attack.chair.code
        if code not in ledgers:
            continue
        index = bisect_right(starts, note.start) - 1
        bar = score.bars[index]
        interval = transposition(attack.chair, written, overrides)
        spelling = (
            interval.spell(attack.pitch, bar.fifths, bar.mode, spelling=note.spelling)
            if attack.chair.section != PERC
            else None
        )
        ledgers[code][
            code,
            note.voice,
            index,
            Fraction(note.start - bar.start, PPQ),
            Fraction(note.stop - note.start, PPQ),
            attack.pitch,
            spelling,
            note.detached,
        ] += 1
        for j in range(index, bisect_right(starts, note.stop - 1)):
            activity[code].add(j)
    return ledgers, activity


def _part_roster(item, chair):
    require(item.get("id") == part_id(chair), f"Wrong score-part ID for {part_name(chair)}")
    require(item.findtext("part-name") == part_name(chair), f"Wrong name for {part_id(chair)}")
    score_instruments = {e.get("id") for e in item.findall("score-instrument")}
    instruments = {}
    for inst in item.findall("midi-instrument"):
        name = inst.get("id")
        require(
            name in score_instruments and name not in instruments, f"Unexpected instrument {name}"
        )
        if chair is not None and chair.section == PERC:
            percussion_key = int(inst.findtext("midi-unpitched")) - 1
            require(0 <= percussion_key <= 127, f"Invalid percussion key for {name}")
            require(inst.findtext("midi-channel") == "10", f"Invalid percussion channel for {name}")
            instruments[name] = percussion_key
        else:
            require(
                chair is not None and int(inst.findtext("midi-program")) == chair.part.gm + 1,
                f"Wrong MIDI program for {name}",
            )
            instruments[name] = None
    require(set(instruments) == score_instruments, "Missing an instrument definition")
    return instruments


def _check_part(part, reader, score, chair, written, overrides, activity):
    measures = part.findall("measure")
    require(len(measures) == len(score.bars), f"Wrong measure count for {reader.code}")
    interval = transposition(chair, written, overrides)
    transposition_fields = interval.diatonic, interval.chromatic, interval.octave_change
    is_percussion = chair is not None and chair.section == PERC
    for i, (measure, bar) in enumerate(zip(measures, score.bars, strict=True)):
        number = i + 1 - score.bars[0].short
        context = f"{reader.code} measure {number}"
        require(measure.get("number") == str(number), f"Wrong measure number in {context}")
        require(
            (measure.get("implicit") == "yes") == bar.short, f"Wrong pickup/final flag in {context}"
        )
        require(reader.start == Fraction(bar.start, PPQ), f"Wrong measure onset in {context}")
        length = Fraction(bar.stop - bar.start, PPQ)
        final = reader.measure(measure, i, length)
        expected_key = None if is_percussion else (interval.signature(bar.fifths)[0], bar.mode)
        require(reader.state.key == expected_key, f"Wrong key in {context}")
        require(reader.state.meter == bar.meter, f"Wrong meter in {context}")
        require(reader.state.clef == _CLEFS[part_clef(chair)], f"Wrong clef in {context}")
        require(reader.state.interval == transposition_fields, f"Wrong transposition in {context}")
        require(final == (i == len(measures) - 1), f"Wrong final barline in {context}")
    require(not reader.pending, f"Unclosed ties in {reader.code}")
    require(not reader.pending_wedges, f"Unclosed editorial wedges in {reader.code}")
    require(
        reader.empty == set(range(len(measures))) - activity,
        f"Wrong empty measures in {reader.code}",
    )
    past = -1
    for i, amount in reader.rest_runs.items():
        require(i >= past and amount > 1, f"Overlapping/invalid multiple rest in {reader.code}")
        past = i + amount
        for j in range(i, past):
            require(
                j in reader.empty and not score.bars[j].short,
                f"Invalid multiple rest in {reader.code}",
            )
            a, b = score.bars[i], score.bars[j]
            require(
                (a.meter, a.fifths, a.mode) == (b.meter, b.fifths, b.mode),
                f"Multiple rest crosses a signature change in {reader.code}",
            )


def audit_musicxml(score, path, *, written=False, chair=None, transpositions=None, expression=None):
    """Audit the reopened score without consulting the writer's tokens or XML helpers."""
    check_transpositions(score.chairs, transpositions)
    chairs = score.chairs or (None,)
    if chair is not None:
        require(chair in chairs, f"Unknown player {chair}")
        chairs = (chair,)
    expected, activity = _expected_ledgers(score, chairs, written, transpositions)
    if expression is not None:
        validate_expression(score, expression)
    dynamics, hairpins = {}, {}
    if expression is not None:
        for mark in expression.dynamics:
            dynamics.setdefault(mark.chair, Counter())[Fraction(mark.tick, PPQ), mark.level] += 1
        for mark in expression.hairpins:
            hairpins.setdefault(mark.chair, Counter())[
                Fraction(mark.start, PPQ), Fraction(mark.stop, PPQ), mark.direction
            ] += 1
    expected_tempo = {
        Fraction(start, PPQ): 60 * (stop - start) / (PPQ * (b - a))
        for (start, a), (stop, b) in pairwise(score.clock)
    }
    roster = {}
    parts = notes = segments = multirests = 0
    dynamics_count = hairpins_count = 0
    concert = False
    with open(path, "rb") as stream:
        parse = ET.iterparse(stream, events=("start", "end"))
        _, root = next(parse)
        require(root.tag == "score-partwise", "Expected a partwise MusicXML document")
        for event, elem in parse:
            if event != "end":
                continue
            if elem.tag == "defaults":
                concert = elem.find("concert-score") is not None
            elif elem.tag == "part-list":
                entries = elem.findall("score-part")
                require(len(entries) == len(chairs), "Wrong MusicXML roster size")
                roster = {
                    part_id(chair): _part_roster(item, chair)
                    for item, chair in zip(entries, chairs, strict=True)
                }
            elif elem.tag == "part":
                require(parts < len(chairs), "Extra score part")
                chair = chairs[parts]
                code = part_id(chair)
                require(
                    elem.get("id") == code and code in roster,
                    f"Unexpected MusicXML part {elem.get('id')!r}",
                )
                reader = _PartReader(code, roster[code])
                _check_part(elem, reader, score, chair, written, transpositions, activity[code])
                compare(reader.ledger, expected[code], f"MusicXML written attacks in {code}")
                compare(
                    reader.dynamics,
                    dynamics.get(code, Counter()),
                    f"MusicXML editorial dynamics in {code}",
                )
                compare(
                    reader.hairpins,
                    hairpins.get(code, Counter()),
                    f"MusicXML editorial wedges in {code}",
                )
                wanted = expected_tempo if parts == 0 else {}
                require(
                    reader.tempo.keys() == wanted.keys(), f"Wrong tempo anchor locations in {code}"
                )
                require(
                    all(
                        isclose(tempo, wanted[tick], rel_tol=1e-10)
                        for tick, tempo in reader.tempo.items()
                    ),
                    f"Wrong tempo map in {code}",
                )
                parts += 1
                notes += reader.ledger.total()
                segments += reader.segments
                multirests += len(reader.rest_runs)
                dynamics_count += reader.dynamics.total()
                hairpins_count += reader.hairpins.total()
                root.remove(elem)
    require(parts == len(chairs), "Missing MusicXML parts")
    require(concert == (not written), "Wrong concert-score flag")
    report = {
        "attacks": notes,
        "parts": parts,
        "measures": len(score.bars),
        "tied_and_untied_segments": segments,
        "tempo_changes": len(expected_tempo),
        "multiple_rests": multirests,
    }
    if expression is not None:
        report.update(editorial_dynamics=dynamics_count, editorial_hairpins=hairpins_count)
    return report
