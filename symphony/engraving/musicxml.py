"""Write a partwise MusicXML edition directly from the symphonic score."""

import xml.etree.ElementTree as ET
from itertools import groupby
from pathlib import Path

from orchestra.parts import PERC
from symphony.score import PPQ

from ._files import output_file
from .expressive import expression_events
from .pitch import (
    CLEFS,
    check_transpositions,
    midi_routes,
    part_clef,
    part_id,
    part_name,
    short_name,
    transposition,
)
from .rhythm import Layout, bar_tokens, rest_runs
from .tempo import bars_with_tempo, rehearsal_marks, visible_tempos

_HEADER = b"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0">
"""


def element(parent, tag, value=None, **attrs):
    child = ET.SubElement(parent, tag, {key.replace("_", "-"): str(v) for key, v in attrs.items()})
    if value is not None:
        child.text = str(value)
    return child


def _percussion(chair):
    return chair is not None and chair.section == PERC


def _instrument_id(chair, pitch=None):
    suffix = "I" if pitch is None else f"K{pitch:03d}"
    return f"{part_id(chair)}-{suffix}"


def _roster(root, chairs, layout):
    roster = element(root, "part-list")
    routes = {chair: (port, channel) for chair, port, channel in midi_routes(layout.score.chairs)}
    drums = {}
    for note, attack in layout.score.rows():
        if _percussion(attack.chair):
            drums.setdefault(attack.chair, set()).add(attack.pitch)
    families = groupby(chairs, key=lambda chair: chair.part.family if chair is not None else "")
    for number, (family, group) in enumerate(families, 1):
        members = tuple(group)
        if len(members) > 1:
            elem = element(roster, "part-group", type="start", number=number)
            element(elem, "group-name", family)
            element(elem, "group-symbol", "bracket")
            element(elem, "group-barline", "yes")
        for chair in members:
            part = element(roster, "score-part", id=part_id(chair))
            element(part, "part-name", part_name(chair))
            element(part, "part-abbreviation", short_name(chair))
            if chair is None:
                continue
            keys = sorted(drums[chair]) if _percussion(chair) else [None]
            for key in keys:
                score_inst = element(part, "score-instrument", id=_instrument_id(chair, key))
                name = part_name(chair) if key is None else f"{part_name(chair)} · MIDI key {key}"
                element(score_inst, "instrument-name", name)
            port, channel = routes[chair]
            for key in keys:
                instrument = _instrument_id(chair, key)
                if 0 < port < 16:
                    element(part, "midi-device", "Orchestra", id=instrument, port=port + 1)
                midi_inst = element(part, "midi-instrument", id=instrument)
                element(midi_inst, "midi-channel", channel + 1)
                if key is None:
                    element(midi_inst, "midi-program", chair.part.gm + 1)
                else:
                    element(midi_inst, "midi-unpitched", key + 1)
        if len(members) > 1:
            element(roster, "part-group", type="stop", number=number)


def _attributes(measure, bar, previous, chair, interval, multirest):
    unpitched = _percussion(chair)
    new_key = not unpitched and (
        previous is None or (bar.fifths, bar.mode) != (previous.fifths, previous.mode)
    )
    new_meter = previous is None or bar.meter != previous.meter
    if not (new_key or new_meter or multirest):
        return
    attributes = element(measure, "attributes")
    if previous is None:
        element(attributes, "divisions", PPQ)
    if new_key:
        key = element(attributes, "key")
        element(key, "fifths", interval.signature(bar.fifths)[0])
        element(key, "mode", bar.mode)
    if new_meter:
        time = element(attributes, "time")
        element(time, "beats", bar.numerator)
        element(time, "beat-type", bar.denominator)
    if previous is None:
        sign, line = CLEFS[part_clef(chair)]
        clef = element(attributes, "clef")
        element(clef, "sign", sign)
        if line is not None:
            element(clef, "line", line)
        if unpitched:
            element(element(attributes, "staff-details"), "staff-lines", 1)
        if interval.diatonic or interval.chromatic or interval.octave_change:
            transpose = element(attributes, "transpose")
            element(transpose, "diatonic", interval.diatonic)
            element(transpose, "chromatic", interval.chromatic)
            if interval.octave_change:
                element(transpose, "octave-change", interval.octave_change)
    if multirest:
        element(element(attributes, "measure-style"), "multiple-rest", multirest, use_symbols="no")


def _direction(measure, tempo, rehearsal, playback):
    if tempo is not None:
        direction = element(measure, "direction", placement="above")
        metronome = element(element(direction, "direction-type"), "metronome")
        element(metronome, "beat-unit", "quarter")
        element(metronome, "per-minute", tempo)
    if rehearsal is not None:
        direction = element(measure, "direction", placement="above")
        element(element(direction, "direction-type"), "rehearsal", rehearsal, enclosure="rectangle")
    for offset, rate in playback:
        sound = element(measure, "sound", tempo=f"{rate:.12f}")
        if offset:
            element(sound, "offset", offset)


def _tied_flags(token):
    if token.chord is None:
        return ()
    return ("stop",) * (token.start > token.chord.start) + ("start",) * (
        token.stop < token.chord.stop
    )


def _write_pitch(note, chair, tone, interval, source_bar):
    if _percussion(chair):
        position = element(note, "unpitched")
        element(position, "display-step", "B")
        element(position, "display-octave", 4)
    else:
        p = element(note, "pitch")
        name, alter, octave = interval.spell(
            tone.attack.pitch, source_bar.fifths, source_bar.mode, spelling=tone.note.spelling
        )
        if not 0 <= octave <= 9:
            raise ValueError(
                f"{part_name(chair)} pitch {name}{octave} is outside MusicXML octaves 0–9"
            )
        element(p, "step", name)
        if alter:
            element(p, "alter", alter)
        element(p, "octave", octave)


def _note(measure, token, voice, chair, interval, source_bar, hidden):
    chord = token.chord
    flags = _tied_flags(token)
    for index, tone in enumerate(chord.tones if chord is not None else (None,)):
        attrs = {"print_object": "no", "print_spacing": "no"} if tone is None and hidden else {}
        note = element(measure, "note", **attrs)
        if index:
            element(note, "chord")
        if tone is None:
            element(note, "rest")
        else:
            _write_pitch(note, chair, tone, interval, source_bar)
        element(note, "duration", token.value.ticks)
        for flag in flags:
            element(note, "tie", type=flag)
        if tone is not None and _percussion(chair):
            element(note, "instrument", id=_instrument_id(chair, tone.attack.pitch))
        element(note, "voice", voice)
        element(note, "type", token.value.xml)
        for _ in range(token.value.dots):
            element(note, "dot")
        if token.triplet:
            ratio = element(note, "time-modification")
            element(ratio, "actual-notes", 3)
            element(ratio, "normal-notes", 2)
        bracket_start = index == 0 and token.bracket_start
        bracket_stop = index == 0 and token.bracket_stop
        detached = tone is not None and token.start == chord.start and tone.note.detached
        if flags or bracket_start or bracket_stop or detached:
            notations = element(note, "notations")
            for flag in flags:
                element(notations, "tied", type=flag)
            if bracket_start:
                element(notations, "tuplet", type="start", number=1, bracket="yes")
            if bracket_stop:
                element(notations, "tuplet", type="stop", number=1)
            if detached:
                element(element(notations, "articulations"), "staccato")


def _expression(measure, offset, kind, level):
    direction = element(measure, "direction", placement="below")
    item = element(direction, "direction-type")
    if kind == "level":
        element(element(item, "dynamics", enclosure="bracket"), level)
    else:
        element(item, "wedge", type=level, number=1)
    if offset:
        element(direction, "offset", offset)


def _part(layout, chair, interval, tempos, marks, playback, compact, expression):
    part = ET.Element("part", id=part_id(chair))
    empty_runs = rest_runs(layout, chair, set(tempos) | set(marks)) if compact else {}
    score = layout.score
    annotations = iter(expression)
    item = next(annotations, None)
    for i, bar in enumerate(score.bars):
        attrs = {"implicit": "yes"} if bar.short else {}
        measure = element(part, "measure", number=layout.number(i), **attrs)
        _attributes(
            measure, bar, score.bars[i - 1] if i else None, chair, interval, empty_runs.get(i)
        )
        _direction(measure, tempos.get(i), marks.get(i), playback[i] if playback else ())
        while item is not None and item[0] < bar.stop:
            tick, kind, value = item
            _expression(measure, tick - bar.start, kind, value)
            item = next(annotations, None)
        voices = layout.voices(chair, i)
        if voices:
            for j, (voice, chords) in enumerate(sorted(voices.items())):
                if j:
                    element(element(measure, "backup"), "duration", bar.stop - bar.start)
                for token in bar_tokens(chords, bar, pickup=i == 0 and bar.short):
                    source_i = score.locate(token.chord.start)[0] if token.chord is not None else i
                    _note(measure, token, voice, chair, interval, score.bars[source_i], j > 0)
        else:
            note = element(measure, "note")
            element(note, "rest", measure="yes")
            element(note, "duration", bar.stop - bar.start)
            element(note, "voice", 1)
        if i == len(score.bars) - 1:
            element(element(measure, "barline", location="right"), "bar-style", "light-heavy")
    return part


def write_musicxml(
    score,
    path,
    *,
    written=False,
    title="Untitled",
    subtitle="",
    composer="",
    chair=None,
    transpositions=None,
    rehearsal_interval=16,
    expression=None,
):
    """Write all chairs, or one optional player part with compressed empty measures."""
    layout = Layout(score)
    check_transpositions(score.chairs, transpositions)
    if chair is not None and chair not in layout.chairs:
        raise ValueError(f"Unknown player {chair}")
    if type(rehearsal_interval) is not int or rehearsal_interval < 0:
        raise ValueError("Rehearsal interval must be a nonnegative integer")
    chairs = layout.chairs if chair is None else (chair,)
    events = expression_events(score, expression)
    path = Path(path)
    page_data = ET.Element("header")
    element(element(page_data, "work"), "work-title", title)
    if subtitle:
        element(page_data, "movement-title", subtitle)
    identity = element(page_data, "identification")
    if composer:
        element(identity, "creator", composer, type="composer")
    encoding = element(identity, "encoding")
    element(encoding, "software", "Inverse Orchestra")
    if expression is not None:
        element(
            encoding,
            "encoding-description",
            "Editorial dynamics and wedges inferred from the mixed ensemble envelope.",
        )
    if not written:
        element(element(page_data, "defaults"), "concert-score")
    _roster(page_data, chairs, layout)
    tempos = visible_tempos(score)
    marks = rehearsal_marks(layout, rehearsal_interval)
    playback = bars_with_tempo(score)
    with output_file(path) as temporary, temporary.open("wb") as stream:
        stream.write(_HEADER)
        for item in page_data:
            ET.indent(item, space="  ", level=1)
            stream.write(b"  " + ET.tostring(item, encoding="utf-8") + b"\n")
        for i, player in enumerate(chairs):
            interval = transposition(player, written, transpositions)
            part = _part(
                layout,
                player,
                interval,
                tempos if i == 0 else {},
                marks if i == 0 else {},
                playback if i == 0 else (),
                chair is not None,
                events.get(part_id(player), ()),
            )
            ET.indent(part, space="  ", level=1)
            stream.write(b"  " + ET.tostring(part, encoding="utf-8") + b"\n")
        stream.write(b"</score-partwise>\n")
    return path
