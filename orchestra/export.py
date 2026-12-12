"""Portable notation, an exact audit trail and playback timed to the recording."""

import csv
import xml.etree.ElementTree as ET

import mido
import numpy as np

from .engrave import cue, spell
from .notation import Q, tokens
from .parts import ORDER, PARTS, PERC


def node(parent, tag, text=None, **attrs):
    child = ET.SubElement(parent, tag, **{k: str(v) for k, v in attrs.items()})
    if text is not None:
        child.text = str(text)
    return child


def xml_note(bar, tok, k, key, voice, unit=4):
    notes = tok.chord.notes if tok.chord else [None]
    for i, n in enumerate(notes):
        item = node(bar, "note")
        if i:
            node(item, "chord")
        if n is None:
            node(item, "rest")
        elif k == PERC:
            p = node(item, "unpitched")
            node(p, "display-step", "C")
            node(p, "display-octave", 5)
        else:
            p = node(item, "pitch")
            name, alt, octave = spell(n.pitch, key)
            node(p, "step", name.upper())
            if alt:
                node(p, "alter", alt)
            node(p, "octave", octave)
        node(item, "duration", tok.duration)
        for enabled, kind in [(tok.tie_in, "stop"), (tok.tie_out, "start")]:
            if enabled:
                node(item, "tie", type=kind)
        node(item, "voice", voice + 1)
        node(
            item,
            "type",
            {1: "whole", 2: "half", 4: "quarter", 8: "eighth", 16: "16th", 32: "32nd"}[
                tok.denom * unit // 4
            ],
        )
        if tok.dot:
            node(item, "dot")
        if tok.tuplet:
            tm = node(item, "time-modification")
            node(tm, "actual-notes", 3)
            node(tm, "normal-notes", 2)
        mark = []
        if tok.tie_in:
            mark.append(("tied", "stop"))
        if tok.tie_out:
            mark.append(("tied", "start"))
        if i == 0 and tok.tuplet:
            if tok.start % Q == 0:
                mark.append(("tuplet", "start"))
            if (tok.start + tok.duration) % Q == 0:
                mark.append(("tuplet", "stop"))
        if mark or (n and (n.roll or n.detached)):
            nt = node(item, "notations")
            for tag, kind in mark:
                node(nt, tag, type=kind)
            if n and n.roll:
                node(node(nt, "ornaments"), "tremolo", 3, type="single")
            if n and n.detached and not tok.tie_in:
                node(node(nt, "articulations"), "staccato")


def xml(score, path, title, subtitle, credit, *, catalog=PARTS, order=ORDER):
    root = ET.Element("score-partwise", version="4.0")
    node(node(root, "work"), "work-title", title)
    node(root, "movement-title", subtitle + "  /  audio transcription draft")
    node(node(root, "identification"), "rights", credit)
    roster = node(root, "part-list")
    grid = score.grid
    order = [k for k in order if k in score.parts]
    channel = 0
    for k in order:
        inst = catalog[k]
        part = node(roster, "score-part", id="P" + str(k))
        node(part, "part-name", inst.name)
        node(part, "part-abbreviation", inst.short)
        si = node(part, "score-instrument", id=f"P{k}-I1")
        node(si, "instrument-name", inst.name)
        mi = node(part, "midi-instrument", id=f"P{k}-I1")
        node(mi, "midi-channel", 10 if k == PERC else channel % 15 + 1 + (channel % 15 >= 9))
        node(mi, "midi-program", inst.gm + 1)
        if k != PERC:
            channel += 1
    for k in order:
        part = node(root, "part", id="P" + str(k))
        prev = None
        for j, (a, b) in enumerate(zip(grid.bars, grid.bars[1:])):
            a, b = int(a), int(b)
            bar = node(part, "measure", number=j + 1)
            if b - a != prev:
                att = node(bar, "attributes")
                if j == 0:
                    node(att, "divisions", Q * grid.unit // 4)
                    key = node(att, "key")
                    node(key, "fifths", score.key if k != PERC else 0)
                    node(key, "mode", score.mode)
                ts = node(att, "time")
                node(ts, "beats", (b - a) // Q)
                node(ts, "beat-type", grid.unit)
                if j == 0:
                    clef = node(att, "clef")
                    sym, line, octave = {
                        "bass": ("F", 4, 0),
                        "treble": ("G", 2, 0),
                        "alto": ("C", 3, 0),
                        "bass_8": ("F", 4, -1),
                        "treble^8": ("G", 2, 1),
                        "percussion": ("percussion", 3, 0),
                    }[catalog[k].clef]
                    node(clef, "sign", sym)
                    node(clef, "line", line)
                    if octave:
                        node(clef, "clef-octave-change", octave)
                    if k == PERC:
                        node(node(att, "staff-details"), "staff-lines", 1)
                prev = b - a
            if k == order[0]:
                if j % 4 == 0:
                    dr = node(bar, "direction", placement="above")
                    node(node(dr, "direction-type"), "rehearsal", cue(grid.time(a)))
                tempo = 60 * 4 / grid.unit * ((b - a) / Q) / (grid.time(b) - grid.time(a))
                node(bar, "sound", tempo=round(tempo, 3))
            active = [c for c in score.parts[k] if c.b > a and c.a < b]
            if not active:
                n = node(bar, "note")
                node(n, "rest", measure="yes")
                node(n, "duration", b - a)
                continue
            if a in score.dynamics:
                dr = node(bar, "direction", placement="below")
                node(node(node(dr, "direction-type"), "dynamics"), score.dynamics[a])
            for v in range(1 + max(c.voice for c in active)):
                if v:
                    node(node(bar, "backup"), "duration", b - a)
                for tok in tokens(active, grid, a, b, v):
                    xml_note(bar, tok, k, score.key, v, grid.unit)
            if j == len(grid.bars) - 2:
                node(node(bar, "barline", location="right"), "bar-style", "light-heavy")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def audit(score, path):
    grid = score.grid
    with path.open("w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "bar",
                "beat_in_bar",
                "quarter_length",
                "staff",
                "voice",
                "midi_pitch",
                "onset_s",
                "end_s",
                "written_onset_s",
                "written_end_s",
                "note_probability",
                "section_score",
                "roll",
            ]
        )
        for k, ch, n in sorted(score.rows(), key=lambda z: (z[1].a, z[0], z[2].pitch)):
            bar = np.searchsorted(grid.bars, ch.a, side="right") - 1
            out.writerow(
                [
                    bar + 1,
                    round(1 + (ch.a - grid.bars[bar]) / Q, 5),
                    round((ch.b - ch.a) / Q * 4 / grid.unit, 5),
                    PARTS[k].name,
                    ch.voice + 1,
                    n.pitch,
                    round(n.start, 4),
                    round(n.end, 4),
                    round(grid.time(ch.a), 4),
                    round(grid.time(ch.b), 4),
                    round(n.confidence, 4),
                    round(n.affinity, 4),
                    int(n.roll),
                ]
            )


def midi(score, path, *, catalog=PARTS, order=ORDER, meter=None):
    """Illustrative rendering of the notated events. Preserve the inferred beat warp."""
    g = score.grid
    mid = mido.MidiFile(type=1, ticks_per_beat=480)

    def track(name, events):
        tr = mid.add_track(name)
        last = 0
        for t, _, msg in sorted(events, key=lambda e: e[:2]):
            msg.time = int(t - last)
            tr.append(msg)
            last = t

    mult = 160 // g.unit
    delay = max(0, round(g.times[0] * 960))
    marks = [(0, 0, mido.MetaMessage("set_tempo", tempo=500000))]
    for i, dt in enumerate(np.diff(g.times)):
        marks.append(
            (
                delay + i * Q * mult,
                1,
                mido.MetaMessage("set_tempo", tempo=round(dt * 1e6 * g.unit / 4)),
            )
        )
    for a, b in zip(g.bars, g.bars[1:]):
        marks.append(
            (
                delay + a * mult,
                2,
                mido.MetaMessage(
                    "time_signature", numerator=meter or int((b - a) // Q), denominator=g.unit
                ),
            )
        )
    track("Pulse map", marks)
    for idx, k in enumerate(i for i in order if i in score.parts):
        chan = 9 if k == PERC else idx % 15 + int(idx % 15 >= 9)
        messages = [
            (0, 0, mido.MetaMessage("midi_port", port=idx // 15)),
            (0, 1, mido.Message("program_change", channel=chan, program=catalog[k].gm)),
        ]
        velocity = 66
        for a, b in zip(g.bars, g.bars[1:]):
            if a in score.dynamics:
                velocity = {"pp": 38, "p": 49, "mp": 58, "mf": 72, "f": 86, "ff": 102}[
                    score.dynamics[a]
                ]
            for c in score.parts[k]:
                if not a <= c.a < b:
                    continue
                for n in c.notes:
                    messages.extend(
                        [
                            (
                                delay + mult * c.a,
                                3,
                                mido.Message(
                                    "note_on", channel=chan, note=n.pitch, velocity=velocity
                                ),
                            ),
                            (
                                delay + mult * c.b,
                                2,
                                mido.Message("note_off", channel=chan, note=n.pitch, velocity=0),
                            ),
                        ]
                    )
        track(catalog[k].name, messages)
    mid.save(path)
