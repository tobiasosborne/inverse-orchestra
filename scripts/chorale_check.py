"""Structural score check for the four monophonic concert-pitch parts of this challenge."""

import sys
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path("outputs/candidate/grading")
NAMES = ("Oboe", "Clarinet", "Horn", "Trombone")
ALIASES = {"S": "Oboe", "A": "Clarinet", "T": "Horn", "B": "Trombone", "French Horn": "Horn"}


def signature(path, reference=False):
    root = ET.parse(path)
    names = {
        r.get("id"): r.findtext("part-name", "").strip()
        for r in root.findall("part-list/score-part")
    }
    parts = []
    cells = Counter()
    for part in root.findall("part"):
        name = names[part.get("id")]
        name = ALIASES.get(name, name) if reference or name == "French Horn" else name
        div = key = ts = None
        grid = []
        for i, m in enumerate(part.findall("measure")):
            pos = Fraction(0)
            for x in m:
                if x.tag == "attributes":
                    if x.find("transpose") is not None:
                        raise ValueError("Supply sounding pitch without transpose")
                    if x.find("divisions") is not None:
                        div = int(x.findtext("divisions"))
                    if x.find("key") is not None:
                        key = int(x.findtext("key/fifths"))
                    if x.find("time") is not None:
                        ts = (int(x.findtext("time/beats")), int(x.findtext("time/beat-type")))
                elif x.tag in ("backup", "forward"):
                    raise ValueError("Use one monophonic voice with explicit rests per part")
                elif x.tag == "note":
                    if any(
                        x.find(q) is not None for q in ("chord", "grace", "tie", "notations/tied")
                    ):
                        raise ValueError("Use one untied note per attack for this chorale")
                    dur = Fraction(int(x.findtext("duration")), div)
                    if dur <= 0:
                        raise ValueError("Nonpositive duration")
                    if x.find("pitch") is not None:
                        p = x.find("pitch")
                        letter = p.findtext("step")
                        alter = Fraction(p.findtext("alter", "0"))
                        octave = int(p.findtext("octave"))
                        fermata = x.find("notations/fermata") is not None
                        cells[name, i, pos, dur, letter, alter, octave, fermata] += 1
                    elif x.find("rest") is None:
                        raise ValueError("Unexpected unpitched event")
                    pos += dur
            grid.append((key, ts, pos))
        parts.append((name, tuple(grid)))
    return sorted(parts), cells


if __name__ == "__main__":
    grid, ref = signature(HERE / "reference.musicxml", reference=True)
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m scripts.chorale_check prediction.musicxml")
    try:
        bars, est = signature(sys.argv[1])
    except (ValueError, TypeError, KeyError, ET.ParseError, ZeroDivisionError) as err:
        sys.exit(f"Outside the four-part challenge format. {err}")
    good = sum((ref & est).values())
    print(
        "Exact written events",
        good,
        "of",
        sum(ref.values()),
        "| Extra",
        sum((est - ref).values()),
        "| Grid and parts agree",
        bars == grid,
    )
    sys.exit(0 if ref == est and grid == bars else 1)
