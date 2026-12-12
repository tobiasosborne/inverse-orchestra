"""Re-read every exported score, instrumental part and MIDI track independently."""

import json
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

import mido
from lxml import etree
from pypdf import PdfReader


def schema():
    root = Path("runs/schema")
    from scripts.fetch import download

    for name in ("xml.xsd", "xlink.xsd", "musicxml.xsd"):
        download("https://raw.githubusercontent.com/w3c/musicxml/v4.0/schema/" + name, root / name)
    f = root / "musicxml.xsd"
    return etree.XMLSchema(
        etree.fromstring(
            f.read_bytes().replace(b"http://www.musicxml.org/xsd/", b""),
            base_url=f.resolve().as_uri(),
        )
    )


def read(path):
    """Collapse ties and restore concert pitch, keeping each note's written position."""
    doc = ET.parse(path)
    names = {p.get("id"): p.findtext("part-name") for p in doc.findall("part-list/score-part")}
    out = {}
    for part in doc.findall("part"):
        name = names[part.get("id")]
        shift = diatonic = 0
        notes = []
        bars = []
        start = 0
        tie = None
        key = meter = div = None
        for i, bar in enumerate(part.findall("measure")):
            pos = length = 0
            for n in bar:
                if n.tag == "attributes":
                    if n.find("divisions") is not None:
                        div = int(n.findtext("divisions"))
                    if n.find("time") is not None:
                        meter = (int(n.findtext("time/beats")), int(n.findtext("time/beat-type")))
                    if n.find("key") is not None:
                        key = int(n.findtext("key/fifths"))
                    if n.find("transpose") is not None:
                        octaves = int(n.findtext("transpose/octave-change", "0"))
                        shift = int(n.findtext("transpose/chromatic")) + 12 * octaves
                        diatonic = int(n.findtext("transpose/diatonic", "0")) + 7 * octaves
                if n.tag == "note" and n.find("grace") is not None:
                    continue
                if n.tag not in {"backup", "forward", "note"}:
                    continue
                dt = Fraction(int(n.findtext("duration")) * 12, div)
                assert dt.denominator in (1, 2) and dt > 0
                if dt.denominator == 1:
                    dt = int(dt)
                if n.tag == "backup":
                    pos -= dt
                    continue
                pitch = n.find("pitch")
                if pitch is not None:
                    assert n.find("chord") is None
                    letter = "CDEFGAB".index(pitch.findtext("step"))
                    octv = int(pitch.findtext("octave"))
                    midi = (
                        12 * (octv + 1)
                        + (0, 2, 4, 5, 7, 9, 11)[letter]
                        + int(pitch.findtext("alter", "0"))
                        + shift
                    )
                    spelled = 7 * octv + letter + diatonic
                    hold = n.find("notations/fermata") is not None
                    kinds = {t.get("type") for t in n.findall("tie")}
                    if "stop" in kinds:
                        assert tie == (start + pos, midi, spelled)
                        notes[-1]["duration"] += dt
                        notes[-1]["fermata"] |= hold
                    else:
                        assert tie is None
                        notes.append(
                            {
                                "pitch": midi,
                                "degree": spelled,
                                "measure": i,
                                "offset": pos,
                                "start": start + pos,
                                "duration": dt,
                                "fermata": hold,
                            }
                        )
                    tie = (start + pos + dt, midi, spelled) if "start" in kinds else None
                pos += dt
                length = max(length, pos)
            assert pos == length and length > 0
            bars.append((meter, length, key))
            start += length
        assert tie is None
        out[name] = (bars, notes, shift)
    return out


def check_folder(folder, spec):
    data = json.loads((folder / "Decisions.json").read_text())
    ids = data["parts"]
    expected = Counter(
        (n["part"], n["start"], n["end"] - n["start"], n["midi_pitch"], n["fermata"])
        for n in data["written_events"]
    )
    assert Counter((k, a, p) for k, a, _, p, _ in expected.elements()) == Counter(
        (n["part"], n["tick"], n["pitch"]) for n in data["attacks"]
    )
    boundaries = data["measure_boundaries_ticks"]
    rhythm = [(tuple(m), b - a) for m, a, b in zip(data["meters"], boundaries, boundaries[1:])]
    assert all(0 < d <= 48 * m[0] // m[1] for m, d in rhythm)
    concert = read(folder / "Concert-score.musicxml")
    assert list(concert) == ids
    totals = Counter()
    for path in folder.rglob("*.musicxml"):
        spec.assertValid(etree.parse(path))
        entries = read(path)
        written = path.name != "Concert-score.musicxml"
        if path.parent == folder:
            assert len(entries) == len(ids)
        else:
            assert len(entries) == 1
        for name, (bars, notes, shift) in entries.items():
            inst = name.split(" in ")[0]
            assert inst in ids
            assert [(m, l) for m, l, _ in bars] == rhythm
            assert shift == (
                {
                    "Clarinet": -2,
                    "Trumpet": -2,
                    "Horn": -7,
                    "Bass clarinet": -14,
                    "English horn": -7,
                    "Flugelhorn": -2,
                    "Alto saxophone": -9,
                    "Baritone saxophone": -21,
                    "Piccolo": 12,
                    "Double bass": -12,
                }.get(inst, 0)
                if written
                else 0
            )
            for _, _, key in bars:
                assert (key * 7 + shift - data["fifths"] * 7) % 12 == 0
            assert notes == concert[inst][1], (path, inst)
            check = Counter(
                (inst, n["start"], n["duration"], n["pitch"], n["fermata"]) for n in notes
            )
            assert check == Counter({k: v for k, v in expected.items() if k[0] == inst}), (
                path,
                inst,
            )
            totals[inst] += 1
        pdf = PdfReader(path.with_suffix(".pdf"))
        assert len(pdf.pages) == 1
        page = pdf.pages[0]
        assert (
            abs(float(page.mediabox.height) - 841.89) < 1
            and abs(float(page.mediabox.width) - 595.28) < 1
        )
        assert len(page.get_contents().get_data()) > 1500
    assert totals == Counter({k: 3 for k in ids})
    file = mido.MidiFile(folder / "Playback.mid")
    assert len(file.tracks) == len(ids) + 1
    events = Counter()
    for tr in file.tracks[1:]:
        pending = {}
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type not in ("note_on", "note_off"):
                continue
            u = Fraction(t * 12, file.ticks_per_beat)
            if msg.type == "note_on" and msg.velocity:
                assert not pending
                pending[msg.note] = u
            else:
                start = pending.pop(msg.note)
                events[tr.name, start, u - start, msg.note] += 1
        assert not pending
    assert events == Counter(k[:4] for k in expected.elements())
    assert abs(file.length - (data["quarter_times"][-1] - data["quarter_times"][0])) < 0.002
    return {
        "events": sum(expected.values()),
        "bars_including_pickup": len(rhythm),
        "pdf_and_musicxml_pairs": len(ids) + 2,
        "midi_roundtrip": True,
    }


def audit(root):
    spec = schema()
    report = {}
    for f in sorted(root.rglob("Decisions.json")):
        report[str(f.parent.relative_to(root))] = check_folder(f.parent, spec)
    assert report
    for p in (root / "Books").glob("*.pdf"):
        assert len(PdfReader(p).pages) == 5
    return report
