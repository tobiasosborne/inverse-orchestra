"""One ledger for violin chords and a two-staff piano, with exact rational durations."""

import itertools
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction as F

import mido
import numpy as np

from edition.notation import segments
from orchestra.export import node, xml_note
from orchestra.notation import Q, Token

CREDIT = "Transcription of KRAISLER v1.0 by Hyemi Kim, Jiyun Park, Sein Lee, Taegyun Kwon, Sunjae Won and Juhan Nam. https://doi.org/10.5281/zenodo.21082251 · CC BY 4.0 · https://creativecommons.org/licenses/by/4.0/"
STAFF = ("Violin", "Piano")


def measure(draft, staff, j):
    a, b = map(int, draft.bars[j : j + 2])
    line = [ch for ch in draft.parts[staff] if ch.a < b and ch.b > a]
    edges = sorted({a, b} | {int(t * 2) / 2 for ch in line for t in (ch.a, ch.b) if a < t < b})
    triple = {k for k in draft.triplets if any(k * Q < t < (k + 1) * Q for t in edges)}
    cuts = set(edges)
    for k in triple:
        cuts.update(range(int(k) * Q, int(k + 1) * Q + 1, 4))
    if min(cuts) < a or max(cuts) > b:
        raise ValueError("Tuplet crosses bar")
    for left, right in itertools.pairwise(sorted(cuts)):
        chord = next((c for c in line if c.a <= left < c.b), None)
        if int(left // Q) in triple:
            delta = right - left
            if delta not in (2, 4):
                raise ValueError("Invalid ternary subdivision")
            yield Token(left, delta, 16 if delta == 2 else 8, False, chord, True)
        else:
            for t, length, den, dot in segments(
                left, right, a, b, draft.reading.meter, chord is None
            ):
                yield Token(t, length, den, dot, chord, False)


def ledger(draft):
    return [
        (part, int(ch.a * 2), int(ch.b * 2), n.pitch)
        for part, line in enumerate(draft.parts)
        for ch in line
        for n in ch.notes
    ]


def write(draft, path):
    root = ET.Element("score-partwise", version="4.0")
    node(node(root, "work"), "work-title", "Violin and piano · Automated draft")
    node(node(root, "identification"), "rights", CREDIT)
    roster = node(root, "part-list")
    for i, inst in enumerate(STAFF):
        k = f"P{i + 1}"
        group = node(roster, "score-part", id=k)
        node(group, "part-name", inst)
        node(group, "part-abbreviation", ("Vln.", "Pno.")[i])
        node(node(group, "score-instrument", id=k + "-I1"), "instrument-name", inst)
        midi = node(group, "midi-instrument", id=k + "-I1")
        node(midi, "midi-channel", i + 1)
        node(midi, "midi-program", 41 if i == 0 else 1)
    for part in range(2):
        voice = node(root, "part", id=f"P{part + 1}")
        for j, (a, b) in enumerate(itertools.pairwise(draft.bars)):
            bar = node(voice, "measure", number=j + 1)
            if j == 0:
                if draft.pickup:
                    bar.set("implicit", "yes")
                attrs = node(bar, "attributes")
                node(attrs, "divisions", 24)
                key = node(attrs, "key")
                node(key, "fifths", draft.key)
                node(key, "mode", draft.mode)
                m = node(attrs, "time")
                node(m, "beats", draft.reading.meter[0])
                node(m, "beat-type", draft.reading.meter[1])
                if part == 1:
                    node(attrs, "staves", 2)
                for staff in range(part + 1):
                    clef = node(attrs, "clef", number=staff + 1)
                    node(clef, "sign", "G" if staff == 0 else "F")
                    node(clef, "line", 2 if staff == 0 else 4)
                if part == 0:
                    tempo = round(60 * draft.reading.quarters / np.median(np.diff(draft.times)))
                    node(bar, "sound", tempo=tempo)
            for staff in range(part + 1):
                if staff:
                    node(node(bar, "backup"), "duration", int(2 * (b - a)))
                length = 0
                for token in measure(draft, part + staff, j):
                    first = len(bar)
                    xml_note(bar, token, 8 if not part else 0, draft.key, staff)
                    length += token.duration
                    for note in list(bar)[first:]:
                        note.find("duration").text = str(round(2 * token.duration))
                        if part:
                            marks = note.find("notations")
                            number = ET.Element("staff")
                            number.text = str(staff + 1)
                            note.insert(
                                list(note).index(marks) if marks is not None else len(note), number
                            )
                if length != b - a:
                    raise ValueError("Bar length mismatch")
            if j == len(draft.bars) - 2:
                node(node(bar, "barline", location="right"), "bar-style", "light-heavy")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def count_events(file):
    """Independent re-read of both staves, chord continuations and ties."""
    result = []
    root = ET.parse(file)
    for k, part in enumerate(root.findall("part")):
        measure_start = 0
        ties = {}
        for bar in part.findall("measure"):
            pos = maxpos = measure_start
            for event in bar:
                if event.tag == "backup":
                    pos -= int(event.findtext("duration"))
                if event.tag != "note":
                    continue
                dt = int(event.findtext("duration"))
                if event.find("chord") is None:
                    start = pos
                    pos += dt
                end = start + dt
                maxpos = max(maxpos, end)
                p = event.find("pitch")
                if p is None:
                    continue
                pitch = (
                    12 * (int(p.findtext("octave")) + 1)
                    + "C D EF G A B".index(p.findtext("step"))
                    + int(p.findtext("alter", "0"))
                )
                staff = k + int(event.findtext("staff", "1")) - 1
                signs = {t.get("type") for t in event.findall("tie")}
                if "stop" in signs:
                    idx = ties.pop((staff, pitch, start))
                    result[idx] = (staff, result[idx][1], end, pitch)
                else:
                    idx = len(result)
                    result.append((staff, start, end, pitch))
                if "start" in signs:
                    ties[staff, pitch, end] = idx
            measure_start = maxpos
        if ties:
            raise ValueError("Open tie")
    return Counter(result)


def playback(draft, path):
    midi = mido.MidiFile(ticks_per_beat=480)
    conductor = midi.add_track("Pulse")
    count, unit = draft.reading.meter
    conductor.append(mido.MetaMessage("time_signature", numerator=count, denominator=unit))
    step = round(480 * draft.reading.quarters)
    for i, dt in enumerate(np.diff(draft.times)):
        tempo = round(1e6 * dt / draft.reading.quarters)
        conductor.append(mido.MetaMessage("set_tempo", tempo=tempo, time=step if i else 0))
    for k, name in enumerate(("Violin", "Piano RH", "Piano LH")):
        track = midi.add_track(name)
        track.append(mido.Message("program_change", program=40 if k == 0 else 0, channel=k))
        seq = []
        for ch in draft.parts[k]:
            for n in ch.notes:
                seq.extend([(round(ch.a * 40), 1, n.pitch), (round(ch.b * 40), 0, n.pitch)])
        previous = 0
        for t, on, p in sorted(seq):
            track.append(
                mido.Message(
                    "note_on" if on else "note_off",
                    channel=k,
                    note=p,
                    velocity=75 if on else 0,
                    time=t - previous,
                )
            )
            previous = t
    midi.save(path)
    events = Counter()
    for k, track in enumerate(mido.MidiFile(path).tracks[1:]):
        t = 0
        notes = {}
        for msg in track:
            t += msg.time
            if msg.type == "note_on":
                notes[msg.note] = t
            if msg.type == "note_off":
                events[k, F(notes.pop(msg.note), 20), F(t, 20), msg.note] += 1
        if notes:
            raise ValueError("MIDI note not released")
    if events != Counter(ledger(draft)):
        raise ValueError("Unexpected MIDI timing")
