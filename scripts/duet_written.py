"""Re-read scored duets independently of the beat tracker and note allocator."""

import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction as F

from .duet_metrics import summary


def symbolic(path):
    root = ET.parse(path)
    indices = {}
    for part in root.findall("part-list/score-part"):
        name = part.findtext("part-name", "").lower()
        if "violin" in name:
            indices[part.get("id")] = 1
        elif "piano" in name:
            indices[part.get("id")] = 0
        else:
            raise ValueError(f"Unknown part name {name}")
    if sorted(indices.values()) != [0, 1]:
        raise ValueError("Expected one violin and one piano")
    rows = []
    grids = {}
    graces = 0
    clipped = 0
    for part in root.findall("part"):
        inst = indices[part.get("id")]
        pending = defaultdict(list)
        meters = []
        div = meter = None
        whole = F(0)
        for j, bar in enumerate(part.findall("measure")):
            pos = length = start = F(0)
            for x in bar:
                if x.tag == "attributes":
                    if x.find("divisions") is not None:
                        div = F(x.findtext("divisions"))
                    if x.find("time") is not None:
                        meter = (int(x.findtext("time/beats")), int(x.findtext("time/beat-type")))
                    if x.find("transpose") is not None:
                        raise ValueError("A concert-pitch score is required")
                elif x.tag in ("backup", "forward"):
                    pos += (-1 if x.tag == "backup" else 1) * F(x.findtext("duration")) / div
                    length = max(length, pos)
                elif x.tag == "note":
                    if x.find("grace") is not None:
                        graces += 1
                        continue
                    dur = F(x.findtext("duration")) / div
                    if x.find("chord") is None:
                        start = pos
                        pos += dur
                    length = max(length, start + dur)
                    pitch = x.find("pitch")
                    if pitch is None:
                        continue
                    name = pitch.findtext("step")
                    alt = F(pitch.findtext("alter", "0"))
                    octave = int(pitch.findtext("octave"))
                    p = 12 * (octave + 1) + "C D EF G A B".index(name) + alt
                    if p.denominator != 1:
                        raise ValueError("Microtonal reference")
                    p = int(p)
                    hand = int(x.findtext("staff", "1"))
                    marks = {t.get("type") for t in x.findall("tie")}
                    key = (p, whole + start)
                    if "stop" in marks and pending[key]:
                        index = pending[key].pop(0)
                        rows[index][4] += dur
                    else:
                        clipped += int("stop" in marks)
                        index = len(rows)
                        rows.append([inst, j, start, p, dur, hand, (name, alt, octave)])
                    if "start" in marks:
                        pending[p, whole + start + dur].append(index)
            if pos < 0 or length <= 0 or meter is None:
                raise ValueError("Invalid bar")
            meters.append((meter, length))
            whole += length
        clipped += sum(map(len, pending.values()))
        grids[inst] = meters
    return rows, grids, graces, clipped


def written(ref, out):
    expected, bars, graces, clipped = symbolic(ref)
    estimate, proposed, placed, _ = symbolic(out)
    result = {
        "meter": bars[0][0][0] == proposed[0][0][0],
        "grid": bars == proposed,
        "reference_meter": bars[0][0][0],
        "predicted_meter": proposed[0][0][0],
        "bars": [len(bars[0]), len(proposed[0])],
        "graces": [graces, placed],
        "clipped_ties": clipped,
    }
    for key, columns in (("onset", 4), ("written", 5), ("hands", 6), ("spelling", 7)):
        a, b = [Counter(tuple(n[:columns]) for n in group) for group in (expected, estimate)]
        result[key] = summary((a & b).total(), b.total(), a.total())
    for player, name in enumerate(("piano", "violin")):
        a, b = [
            Counter(tuple(n[:5]) for n in group if n[0] == player) for group in (expected, estimate)
        ]
        result[name] = summary((a & b).total(), b.total(), a.total())
    return result


def click_f1(reference, estimate, tol=0.070):
    a = sorted(reference)
    b = sorted(estimate)
    i = j = ok = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol + 1e-8:
            i += 1
            j += 1
            ok += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return summary(ok, len(b), len(a))
