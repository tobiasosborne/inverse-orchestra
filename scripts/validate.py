"""Re-read every measure of a generated score independently of the writer."""

import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import mido
from pypdf import PdfReader


def check(path):
    meta = json.loads((path / "summary.json").read_text())
    root = ET.parse(path / "score.musicxml")
    table = {p.get("id"): p.findtext("part-name") for p in root.findall("part-list/score-part")}
    with open(path / "notes.csv") as f:
        rows = list(csv.DictReader(f))
    divisions = int(root.findtext("part/measure/attributes/divisions"))
    expected = Counter()
    for r in rows:
        staff = r["staff"]
        sig = (
            staff,
            int(r["voice"]),
            int(r["bar"]),
            round((float(r["beat_in_bar"]) - 1) * 12),
            int(r["midi_pitch"]) if staff != "Percussion" else 0,
            round(float(r["quarter_length"]) * divisions),
        )
        expected[sig] += 1
    actual = Counter()
    measures = 0
    for part in root.findall("part"):
        name = table[part.get("id")]
        pending = {}
        bars = part.findall("measure")
        assert len(bars) == meta["bars"]
        for j, bar in enumerate(bars, 1):
            measures += 1
            if (ts := bar.find("attributes/time")) is not None:
                span = int(ts.findtext("beats")) * 4 * divisions // int(ts.findtext("beat-type"))
            t = 0
            for el in bar:
                if el.tag == "backup":
                    assert t == span
                    t -= int(el.findtext("duration"))
                    assert t == 0
                if el.tag != "note":
                    continue
                dur = int(el.findtext("duration"))
                if el.find("chord") is None:
                    start = t
                    t += dur
                else:
                    assert t - start == dur
                if el.find("rest") is not None:
                    continue
                pitch = el.find("pitch")
                if pitch is None:
                    assert name == "Percussion"
                    p = 0
                else:
                    p = (int(pitch.findtext("octave")) + 1) * 12 + "C D EF G A B".index(
                        pitch.findtext("step")
                    )
                    p += int(pitch.findtext("alter", "0"))
                v = int(el.findtext("voice"))
                tie = {e.get("type") for e in el.findall("tie")}
                attack, offset, held = j, start, 0
                if "stop" in tie:
                    attack, offset, held = pending.pop((v, p))
                if "start" in tie:
                    assert (v, p) not in pending
                    pending[v, p] = attack, offset, held + dur
                else:
                    actual[name, v, attack, offset, p, held + dur] += 1
            assert t == span, (name, j, t, span)
        assert not pending
    assert actual == expected, (
        list((actual - expected).items())[:3],
        list((expected - actual).items())[:3],
    )
    mid = mido.MidiFile(path / "score.mid")
    count = sum(x.type == "note_on" and x.velocity > 0 for tr in mid.tracks for x in tr)
    assert count == meta["written_notes"] == len(rows)
    pdf = PdfReader(path / "score.pdf")
    assert len(pdf.pages) == meta["pages"]
    for page in pdf.pages:
        assert page.get_contents().get_data()
    print(path, measures, "staff measures,", count, "note attacks,", len(pdf.pages), "pages OK")


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:] or [f"outputs/{i}" for i in range(1, 6)]:
        check(Path(arg))
