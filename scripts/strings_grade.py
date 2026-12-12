"""Offline part-aware exact rational grader for the selected QuartSet excerpts.

Each file has four monophonic **kern spines with paired **dynam spines.
This parser deliberately fails on layouts it does not support.
"""

import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction as F

import mido
from lxml import etree
from pypdf import PdfReader

from edition.check import schema

from .strings_round import BASE, FREEZE, MODES, SPEC, sha, verify

NAMES = ["Violin I", "Violin II", "Viola", "Cello"]


def position(step, alter, octave):
    return int(
        12 * (octave + 1) + "C D EF G A B".index(step) + alter
    ), 7 * octave + "CDEFGAB".index(step)


def empty():
    return {
        "notes": [],
        "rests": [],
        "bars": [],
        "graces": [],
        "slurs": [],
        "dynamics": [],
        "articulations": [],
    }


def add(track, tie, marks, p, m, offset, start, duration):
    if "stop" in marks:
        if not tie or tie[0] != p:
            raise ValueError("Broken tie")
        n = track["notes"][-1]
        if n[0] + n[1] != start:
            raise ValueError("Non-contiguous tie")
        track["notes"][-1] = (n[0], n[1] + duration, *n[2:])
    else:
        if tie:
            raise ValueError("Unclosed tie")
        track["notes"].append((start, duration, *p, m, offset))
    return (p,) if "start" in marks else None


def normalize_spines(lines):
    """Expand missing dynamics and collapse synchronous two-voice chords only."""
    indices = [i for i, t in enumerate(lines[0]) if t == "**kern"]
    result = []
    split = None
    for row in lines:
        if "*^" in row:
            if split is not None or row.count("*^") != 1 or row.index("*^") not in indices:
                raise ValueError("Unsupported split")
            split = row.index("*^")
            continue
        if "*v" in row:
            if split is None or row[split : split + 2] != ["*v", "*v"]:
                raise ValueError("Unmatched join")
            split = None
            continue
        if split is not None:
            a, b = row[split : split + 2]
            if (a == ".") != (b == "."):
                raise ValueError("Asynchronous voices")
            row[split : split + 2] = ["." if a == "." else a + " " + b]
        if len(row) != len(lines[0]):
            raise ValueError("Unexpected spine count")
        clean = []
        for i in indices:
            clean.append(row[i])
            if lines[0][i + 1 : i + 2] == ["**dynam"]:
                clean.append(row[i + 1])
            else:
                clean.append("**dynam" if row is lines[0] else ".")
        result.append(clean)
    if split is not None:
        raise ValueError("Unclosed split")
    return result


def kern(path, *, panel=False):
    lines = [
        line.split("\t")
        for line in path.read_text().splitlines()
        if line and not line.startswith("!")
    ]
    if panel:
        lines = normalize_spines(lines)
    out = {}
    for col, kind in enumerate(lines[0]):
        if kind != "**kern":
            continue
        assert lines[0][col + 1] == "**dynam"
        staff = next(int(r[col][6:]) for r in lines if r[col].startswith("*staff"))
        track = out[NAMES[staff - 1]] = empty()
        start = offset = F(0)
        meter = key = tie = None
        m = 0
        count = 0
        for row in lines[1:]:
            tok = row[col]
            if tok.startswith("="):
                if offset:
                    track["bars"].append((meter, key, offset))
                    m += 1
                    offset = F(0)
                continue
            if tok.startswith("*M") and "/" in tok:
                meter = tok[2:]
            if tok.startswith("*k["):
                key = tok.count("#") - tok.count("-")
            if tok in ("*^", "*v", "*x"):
                raise ValueError("Spine split")
            if tok.startswith("*"):
                continue
            if row[col + 1] != ".":
                track["dynamics"].append((start, row[col + 1]))
            if tok == ".":
                continue
            extra = []
            if " " in tok:
                if not panel or tie or any(c in tok for c in "[]_qr"):
                    raise ValueError("Unsupported multiple stop")
                tok, *extra = tok.split()
            match = re.search(r"(\d+)(?:%(\d+))?(\.*)", tok)
            d, mul, dots = match.groups()
            dur = F(4 * int(mul or 1), int(d)) * (2 - F(1, 2 ** len(dots)))
            if "r" in tok:
                track["rests"].append((start, dur))
            else:
                letters, acc = re.search(r"([A-Ga-g]+)([#n-]*)", tok).groups()
                octave = 3 + len(letters) if letters.islower() else 4 - len(letters)
                pitch = position(letters[0].upper(), acc.count("#") - acc.count("-"), octave)
                if "q" in tok:
                    track["graces"].append((start, count, *pitch))
                    count += 1
                    continue
                count = 0
                marks = set()
                if "[" in tok or "_" in tok:
                    marks.add("start")
                if "]" in tok or "_" in tok:
                    marks.add("stop")
                tie = add(track, tie, marks, pitch, m, offset, start, dur)
                for other in extra:
                    if re.search(r"(\d+)(?:%(\d+))?(\.*)", other).groups() != match.groups():
                        raise ValueError("Unequal chord durations")
                    name, signs = re.search(r"([A-Ga-g]+)([#n-]*)", other).groups()
                    octv = 3 + len(name) if name.islower() else 4 - len(name)
                    p = position(name[0].upper(), signs.count("#") - signs.count("-"), octv)
                    add(track, None, set(), p, m, offset, start, dur)
                for c in tok:
                    if c in "()":
                        track["slurs"].append((start, c))
                    if c in ("'", "~", "^"):
                        track["articulations"].append(
                            (start, {"'": "staccato", "~": "tenuto", "^": "accent"}[c])
                        )
            offset += dur
            start += dur
        if offset:
            track["bars"].append((meter, key, offset))
        if tie and not panel:
            raise ValueError("Open tie at end of excerpt")
        if tie:
            if sum(track["notes"][-1][:2]) != start:
                raise ValueError("Orphaned tie inside excerpt")
            track["clipped_tie"] = True
    assert set(out) == set(NAMES)
    assert len({tuple(t["bars"]) for t in out.values()}) == 1
    return out


def xml(path):
    root = ET.parse(path)
    names = {x.get("id"): x.findtext("part-name") for x in root.findall("part-list/score-part")}
    out = {}
    for part in root.findall("part"):
        name = names[part.get("id")]
        if name in out:
            raise ValueError("Ambiguous player name")
        track = out[name] = empty()
        start = F(0)
        meter = key = div = tie = None
        count = 0
        for m, bar in enumerate(part.findall("measure")):
            offset = F(0)
            for x in bar:
                if x.tag == "attributes":
                    if x.find("transpose") is not None:
                        raise ValueError("Expected concert pitch")
                    if x.find("time") is not None:
                        meter = x.findtext("time/beats") + "/" + x.findtext("time/beat-type")
                    if x.find("key") is not None:
                        key = int(x.findtext("key/fifths"))
                    if x.find("divisions") is not None:
                        div = int(x.findtext("divisions"))
                elif x.tag == "direction":
                    for mark in x.findall("direction-type/dynamics/*"):
                        track["dynamics"].append((start, mark.tag))
                    for w in x.findall("direction-type/wedge"):
                        if w.get("type") != "stop":
                            track["dynamics"].append(
                                (start, "<" if w.get("type") == "crescendo" else ">")
                            )
                elif x.tag in ("backup", "forward"):
                    raise ValueError("Expected monophonic staves")
                elif x.tag == "note":
                    if x.find("chord") is not None:
                        raise ValueError("Multiple stops")
                    p = x.find("pitch")
                    if p is not None:
                        pitch = position(
                            p.findtext("step"),
                            int(p.findtext("alter", "0")),
                            int(p.findtext("octave")),
                        )
                        if x.find("grace") is not None:
                            track["graces"].append((start, count, *pitch))
                            count += 1
                            continue
                    dur = F(int(x.findtext("duration")), div)
                    if dur <= 0:
                        raise ValueError("Nonpositive duration")
                    if p is not None:
                        tie = add(
                            track,
                            tie,
                            {q.get("type") for q in x.findall("tie")},
                            pitch,
                            m,
                            offset,
                            start,
                            dur,
                        )
                        for sl in x.findall("notations/slur"):
                            track["slurs"].append(
                                (start, "(" if sl.get("type") == "start" else ")")
                            )
                        for art in x.findall("notations/articulations/*"):
                            track["articulations"].append((start, art.tag))
                    else:
                        assert x.find("rest") is not None
                        track["rests"].append((start, dur))
                    start += dur
                    offset += dur
                    count = 0
            track["bars"].append((meter, key, offset))
        if tie:
            raise ValueError("Unclosed tie")
    return out


def table(parts, columns, staff=True, kind="notes"):
    return Counter(
        ((key,) if staff else ()) + tuple(n[i] for i in columns)
        for key, t in parts.items()
        for n in t[kind]
    )


def counts(a, b):
    good = sum((a & b).values())
    return {
        "correct": good,
        "expected": a.total(),
        "predicted": b.total(),
        "f1": 2 * good / (a.total() + b.total()) if a or b else 1.0,
    }


def compare(ref, out):
    result = {}
    for name, ids in [
        ("absolute", (0, 1, 2)),
        ("written", (4, 5, 1, 2)),
        ("spelling", (4, 5, 1, 2, 3)),
    ]:
        for staff in [False, True]:
            result[name + ("_part" if staff else "")] = counts(
                table(ref, ids, staff), table(out, ids, staff)
            )
    for k in ("graces", "articulations", "dynamics", "slurs"):
        cols = (0, 1, 2, 3) if k == "graces" else (0, 1)
        result[k] = counts(table(ref, cols, True, k), table(out, cols, True, k))

    def rests(track):
        result = []
        for a, b in track["rests"]:
            if result and result[-1][1] == a:
                result[-1] = (result[-1][0], a + b)
            else:
                result.append((a, a + b))
        return result

    result["same_parts"] = ref.keys() == out.keys()
    result["same_grid"] = result["same_parts"] and all(
        ref[k]["bars"] == out[k]["bars"] for k in ref
    )
    result["same_rests"] = result["same_parts"] and all(rests(ref[k]) == rests(out[k]) for k in ref)
    result["strict"] = (
        result["same_grid"]
        and result["same_rests"]
        and result["spelling_part"]["f1"] == 1
        and result["graces"]["f1"] == 1
    )
    result["sequence"] = {
        k: [x[2] for x in r["notes"]] == [x[2] for x in out.get(k, empty())["notes"]]
        for k, r in ref.items()
    }
    for key, x in [("reference", ref), ("estimate", out)]:
        t = next(iter(x.values()))
        result[key] = {
            "meters": [m for m, _, _ in t["bars"]],
            "fifths": t["bars"][0][1],
            "quarter_length": str(sum(z[2] for z in t["bars"])),
        }
    return result


def check_exports(path, spec):
    src = xml(path / "Concert-score.musicxml")
    for f in path.rglob("*.musicxml"):
        spec.assertValid(etree.parse(f))
        data = xml(f)
        assert all(src[k] == v for k, v in data.items())
        assert len(PdfReader(f.with_suffix(".pdf")).pages) == 1
    m = mido.MidiFile(path / "Playback.mid")
    midi = Counter()
    for tr in m.tracks[1:]:
        t = 0
        pending = {}
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity:
                assert not pending
                pending[msg.note] = t
            if msg.type == "note_off":
                a = pending.pop(msg.note)
                midi[tr.name, F(a, m.ticks_per_beat), F(t - a, m.ticks_per_beat), msg.note] += 1
        assert not pending
    assert midi == table(src, (0, 1, 2))
    return src


def evaluate(folder=FREEZE):
    xsd = schema()
    if folder == FREEZE:
        verify()
    results = {}
    for item in SPEC["clips"]:
        ref = kern(BASE / "grading" / (item["id"] + ".krn"))
        for mode in MODES:
            label = item["role"] + "/" + mode
            f = folder / label
            out = check_exports(f, xsd)
            if folder == FREEZE:
                assert json.loads((f / "run.json").read_text())["xml"] == sha(
                    f / "Concert-score.musicxml"
                )
            r = results[label] = compare(ref, out)
            print(
                label,
                "absolute",
                r["absolute_part"],
                "written",
                r["written_part"],
                "spelled",
                r["spelling_part"]["correct"],
                "strict",
                r["strict"],
            )
    return results


if __name__ == "__main__":
    (BASE / "initial.json").write_text(json.dumps(evaluate(), indent=2) + "\n")
