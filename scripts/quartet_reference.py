"""Score-only code for training and independent grading of the quartet clock study.

Read the four **kern staves, including simultaneous double stops and independent
subvoices. No alignment or time scaling based on the prediction is permitted.
"""

import re
from dataclasses import dataclass, field
from fractions import Fraction as F

from .quartet_data import TRAINING, digest
from .strings_grade import NAMES, empty, position


def duration(token):
    result = re.search(r"(\d+)(?:%(\d+))?(\.*)", token)
    if not result:
        raise ValueError(f"No duration {token}")
    d, n, dots = result.groups()
    length = F(4 * int(n or 1), int(d)) if int(d) else F(4 * 2 ** len(d))
    return length * (2 - F(1, 2 ** len(dots)))


def pitch(token):
    note, sign = re.search(r"([a-gA-G]+)([#n-]*)", token).groups()
    octave = 3 + len(note) if note.islower() else 4 - len(note)
    return position(note[0].upper(), sign.count("#") - sign.count("-"), octave)


@dataclass
class Spine:
    staff: str
    time: F = F(0)
    ties: dict = field(default_factory=dict)
    graces: int = 0

    def advance(self, token, track, bar):
        if token == ".":
            return
        notes = token.split()
        d = duration(notes[0])
        if "q" in token:
            for n in notes:
                track["graces"].append((self.time, self.graces, *pitch(n)))
                self.graces += 1
            return
        if "r" in token:
            track["rests"].append((self.time, d))
        else:
            self.graces = 0
            for n in notes:
                if duration(n) != d:
                    raise ValueError("Multiple durations inside a chord")
                p = pitch(n)
                continuing = "]" in n or "_" in n
                if continuing and p in self.ties:
                    idx = self.ties.pop(p)
                    a, b, *tail = track["notes"][idx]
                    if a + b != self.time:
                        raise ValueError("Tie crosses a rest")
                    track["notes"][idx] = (a, b + d, *tail)
                else:
                    if continuing and self.time:
                        raise ValueError("Unattached tie")
                    idx = len(track["notes"])
                    track["notes"].append((self.time, d, *p, len(track["bars"]), self.time - bar))
                if "[" in n or "_" in n:
                    self.ties[p] = idx
        self.time += d


def paths(tokens, spines):
    out = []
    j = 0
    while j < len(tokens):
        token = tokens[j]
        spine = spines[j]
        if token == "*^":
            if spine is None or spine.ties:
                raise ValueError("Unsupported split across a tie")
            out.extend((spine, Spine(spine.staff, spine.time)))
        elif token == "*v":
            if j + 1 >= len(tokens) or tokens[j + 1] != "*v":
                raise ValueError("Unpaired join")
            other = spines[j + 1]
            if (
                spine.staff != other.staff
                or spine.time != other.time
                or (spine.ties.keys() & other.ties.keys())
            ):
                raise ValueError("Misaligned voices")
            spine.ties.update(other.ties)
            out.append(spine)
            j += 1
        elif token in ("*x", "*+"):
            raise ValueError("Unsupported path")
        else:
            out.append(spine)
        j += 1
    return out


def read(path):
    rows = [
        line.split("\t")
        for line in path.read_text().splitlines()
        if line and not line.startswith("!")
    ]
    staves = next(row for row in rows if any(s.startswith("*staff") for s in row))
    spines = [
        Spine(NAMES[int(staves[i][6:]) - 1]) if k == "**kern" else None
        for i, k in enumerate(rows[0])
    ]
    if sorted(s.staff for s in spines if s) != sorted(NAMES):
        raise ValueError("Expected standard quartet layout")
    result = {name: empty() for name in NAMES}
    bar = F(0)
    meter = key = None
    for tokens in rows[1:]:
        if len(tokens) != len(spines):
            raise ValueError("Spine count")
        if tokens[0].startswith(("=", "*-")):
            ends = {s.time for s in spines if s}
            if len(ends) != 1 or not meter or key is None:
                raise ValueError(f"Inconsistent measure {ends}")
            end = ends.pop()
            if end > bar:
                for t in result.values():
                    t["bars"].append((meter, key, end - bar))
                bar = end
        elif tokens[0].startswith("*"):
            for tok in tokens:
                if tok.startswith("*M") and "/" in tok:
                    meter = tok[2:]
                if tok.startswith("*k["):
                    key = tok.count("#") - tok.count("-")
            spines = paths(tokens, spines)
        else:
            for tok, s in zip(tokens, spines, strict=True):
                if s:
                    s.advance(tok, result[s.staff], bar)
    for s in spines:
        if s and s.time != bar:
            raise ValueError("Missing closing bar")
        if s and s.ties:
            result[s.staff]["clipped_tie"] = True
    return result


def development(r):
    path = TRAINING / (r["id"] + ".krn")
    if digest(path) != r["reference"]:
        raise ValueError("Training label changed")
    return read(path)
