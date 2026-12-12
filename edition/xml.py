"""MusicXML with explicit divisions, printed meters, transposition and metronome."""

import xml.etree.ElementTree as ET
from dataclasses import replace

from orchestra.chorale_parts import CATALOG
from orchestra.export import node, xml_note
from orchestra.pulse import Q

from .notation import beam_groups, clef, full_name, transposition


def write(ed, path, written=False, solo=None):
    ratio = 2 if ed.info.get("ensemble") == "strings" else 1
    root = ET.Element("score-partwise", version="4.0")
    node(node(root, "work"), "work-title", ed.work.title)
    node(root, "movement-title", ed.work.title)
    identity = node(root, "identification")
    if ed.work.melody:
        node(identity, "creator", ed.work.melody, type="composer")
    if ed.work.source:
        node(identity, "rights", ed.work.source)
    node(
        node(identity, "encoding"),
        "software",
        "String ensemble transcription"
        if ed.info.get("ensemble") == "strings"
        else "Wind quartet transcription",
    )
    parts = ed.parts if solo is None else [solo]
    roster = node(root, "part-list")
    for idx, k in enumerate(parts):
        part = node(roster, "score-part", id=f"P{k}")
        node(part, "part-name", full_name(k, written))
        node(part, "part-abbreviation", CATALOG[k].short)
        inst = node(part, "score-instrument", id=f"P{k}-I1")
        node(inst, "instrument-name", full_name(k, written))
        midi = node(part, "midi-instrument", id=f"P{k}-I1")
        node(midi, "midi-channel", idx + 1)
        node(midi, "midi-program", CATALOG[k].gm + 1)
    for k in parts:
        part = node(root, "part", id=f"P{k}")
        tr = transposition(k, written)
        fifths = tr.key(ed.score.key)
        for i, meter in enumerate(ed.meters):
            bar = node(part, "measure", number=i + int(not ed.pickup))
            if not i and ed.pickup:
                bar.set("implicit", "yes")
            if i in (ed.breaks if solo is None else ed.part_breaks):
                node(bar, "print", **{"new-system": "yes"})
            if not i or meter != ed.meters[i - 1]:
                att = node(bar, "attributes")
                if not i:
                    node(att, "divisions", Q * ratio)
                    key = node(att, "key")
                    node(key, "fifths", fifths)
                    node(key, "mode", ed.score.mode)
                ts = node(att, "time")
                node(ts, "beats", meter[0])
                node(ts, "beat-type", meter[1])
                if not i:
                    symbol, line = {"treble": ("G", 2), "bass": ("F", 4), "alto": ("C", 3)}[
                        clef(k, written)
                    ]
                    c = node(att, "clef")
                    node(c, "sign", symbol)
                    node(c, "line", line)
                    if tr.shift:
                        trans = node(att, "transpose")
                        node(trans, "diatonic", -tr.steps)
                        node(trans, "chromatic", -tr.semitones)
                        if tr.octaves:
                            node(trans, "octave-change", -tr.octaves)
            if not i and k == parts[0]:
                d = node(bar, "direction", placement="above")
                mark = node(node(d, "direction-type"), "metronome")
                node(mark, "beat-unit", "quarter")
                node(mark, "per-minute", ed.tempo)
                node(d, "sound", tempo=ed.tempo)
            seq = ed.notes[k, i]
            beams = beam_groups(seq, meter, ed.bars[i])
            for j, tok in enumerate(seq):
                dynamic = ed.info.get("expression", {}).get(str(k), {}).get(str(tok.start))
                wedge, slur, detached = ed.gestures(k, tok)
                if wedge:
                    dr = node(bar, "direction", placement="below")
                    node(node(dr, "direction-type"), "wedge", type=wedge)
                if dynamic and tok.chord:
                    dr = node(bar, "direction", placement="below")
                    node(node(node(dr, "direction-type"), "dynamics"), dynamic)
                graces = ed.graces(k, tok)
                for idx, g in enumerate(graces):
                    grace = node(bar, "note")
                    node(grace, "grace", slash="yes")
                    p = node(grace, "pitch")
                    node(p, "step", g["step"].upper())
                    if g["alter"]:
                        node(p, "alter", g["alter"])
                    node(p, "octave", g["octave"])
                    node(grace, "voice", 1)
                    node(grace, "type", "16th")
                    if len(graces) > 1:
                        for level in (1, 2):
                            node(
                                grace,
                                "beam",
                                "begin"
                                if not idx
                                else "end"
                                if idx == len(graces) - 1
                                else "continue",
                                number=level,
                            )
                t = tok
                if tok.chord and tr.shift:
                    n = tok.chord.notes[0]
                    t = replace(
                        tok, chord=replace(tok.chord, notes=(replace(n, pitch=n.pitch + tr.shift),))
                    )
                xml_note(bar, t, k, fifths, 0)
                item = bar[-1]
                if ratio > 1:
                    scaled = t.duration * ratio
                    if scaled != int(scaled):
                        raise ValueError("Invalid subdivision")
                    item.find("duration").text = str(int(scaled))
                    if not tok.chord and len(seq) == 1 and (not ed.pickup or i):
                        item.find("rest").set("measure", "yes")
                if tok.chord:
                    step, alter, octave = ed.pitch(tok.chord, tr)
                    written_pitch = item.find("pitch")
                    written_pitch.clear()
                    node(written_pitch, "step", step.upper())
                    if alter:
                        node(written_pitch, "alter", alter)
                    node(written_pitch, "octave", octave)
                if j in beams:
                    labels = [beams[j]]
                    for denom in (16, 32):
                        if tok.denom < denom:
                            break
                        prev = beams[j] != "begin" and seq[j - 1].denom >= denom
                        after = beams[j] != "end" and seq[j + 1].denom >= denom
                        labels.append(
                            "continue"
                            if prev and after
                            else "begin"
                            if after
                            else "end"
                            if prev
                            else "backward hook"
                            if beams[j] == "end"
                            else "forward hook"
                        )
                    for level, label in enumerate(labels, 1):
                        beam = ET.Element("beam", number=str(level))
                        beam.text = label
                        marks = item.find("notations")
                        item.insert(
                            list(item).index(marks) if marks is not None else len(item), beam
                        )
                if slur or detached:
                    marks = item.find("notations")
                    if marks is None:
                        marks = node(item, "notations")
                    if slur:
                        node(marks, "slur", type=slur, number=1)
                    if detached:
                        node(node(marks, "articulations"), "staccato")
                if ed.fermata(tok):
                    marks = item.find("notations")
                    if marks is None:
                        marks = node(item, "notations")
                    node(marks, "fermata", type="upright")
            if i == ed.size - 1:
                node(node(bar, "barline", location="right"), "bar-style", "light-heavy")
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
