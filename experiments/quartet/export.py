"""Write the selected path with exact ticks, including complete triplet groups."""

import itertools
from collections import Counter
from functools import lru_cache

from lxml import etree

from edition.check import read, schema
from edition.notation import Edition, Work, bar_tokens
from edition.xml import write
from orchestra.notation import Token
from orchestra.pulse import Q
from strings.notation import StringEdition, expression
from strings.transcribe import CREDIT, analyze


def tokens(chords, a, b, meter, tuplets):
    start = a
    for beat in sorted(tuplets):
        tick = beat * Q
        if not a <= tick < b:
            continue
        if not any(tick < t < tick + Q for ch in chords for t in (ch.a, ch.b)):
            continue
        if start < tick:
            yield from bar_tokens(chords, start, tick, meter)
        # Split thirds only when a sixteenth triplet actually needs it.
        for group in range(tick, tick + Q, 4):
            cut = any(group + 2 in (ch.a, ch.b) for ch in chords)
            step, denom = (2, 16) if cut else (4, 8)
            for t in range(group, group + 4, step):
                sounding = next((ch for ch in chords if ch.a <= t < ch.b), None)
                yield Token(t, step, denom, False, sounding, True)
        start = tick + Q
    if start < b:
        yield from bar_tokens(chords, start, b, meter)


class QuartetEdition(Edition):
    def __init__(self, score, path, env):
        self.score = score
        self.work = Work("Quartet excerpt", source=CREDIT)
        self.bars = list(map(int, score.grid.bars))
        self.size = path.bars
        self.meters = [path.meter] * path.bars
        self.pickup = 0
        self.fermatas = set()
        self.parts = list(score.parts)
        period = (path.times[-1] - path.times[0]) / path.length
        self.tempo = round(60 / period)
        self.info = {"ensemble": "strings", "pulse_seconds": period, "meters": self.meters}
        expression(score, self.info, env)
        self.notes = {}
        self.weights = []
        for i, (a, b) in enumerate(itertools.pairwise(self.bars)):
            starts = set()
            for k, staff in score.parts.items():
                line = list(tokens(staff, a, b, path.meter, score.grid.tuplets))
                if sum(t.duration for t in line) != b - a:
                    raise ValueError("Incomplete bar")
                self.notes[k, i] = line
                starts.update(t.start for t in line)
            self.weights.append(len(starts) + 0.5 + 0.4 * (b - a) / Q)
        self.breaks = self.plan(False)
        self.part_breaks = self.plan(True)


@lru_cache(maxsize=1)
def validator():
    return schema()


def export(ed, ledger, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    write(ed, dest)
    validator().assertValid(etree.parse(str(dest)))
    check = read(dest)
    restored = Counter(
        (k, n["start"], n["start"] + n["duration"], n["pitch"])
        for k, (_, notes, _) in check.items()
        for n in notes
    )
    if restored != Counter(tuple(n[:4]) for n in ledger):
        raise ValueError("MusicXML and note ledger disagree")
    bars = [
        (m, b - a, ed.score.key)
        for m, (a, b) in zip(ed.meters, itertools.pairwise(ed.bars), strict=True)
    ]
    if len(check) != 4 or any(actual != bars or shift != 0 for actual, _, shift in check.values()):
        raise ValueError("Incorrect time, key or transposition")
    return {"bars": ed.bars, "meters": ed.meters, "key": ed.score.key, "notes": ledger}


def baseline(audio, cache, players, dest):
    score, info, _, _, _, _ = analyze(audio, cache, players)
    ed = StringEdition(score, info, Work("Quartet excerpt", source=CREDIT))
    ledger = [
        [n["part"], n["tick"], n["stop"], n["pitch"], n["onset"], n["release"]]
        for n in info["attacks"]
    ]
    return export(ed, ledger, dest)


def predict(model, d, dest):
    score, ledger, ranking = model.predict(d)
    ed = QuartetEdition(score, ranking[0][0], d["env"])
    result = export(ed, ledger, dest)
    result["paths"] = [
        {"meter": p.meter, "bars": p.bars, "pulses": len(p.times) - 1, "score": v}
        for p, v in ranking[:10]
    ]
    result["times"] = ranking[0][0].times.tolist()
    return result
