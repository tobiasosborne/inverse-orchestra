"""Teaching and selection music only. These generators cannot load the reserved work."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from experiments.acoustics.music import calls, crossing_light
from experiments.cantabile import Line, Tone
from orchestra.parts import PARTS, REF_NAMES
from scripts.cantabile_listen import piece
from scripts.colours_listen import miniature
from scripts.library_listen import score as stair
from symphony.performance import DeskSpec
from symphony.score import Attack, Bar, Chair, Score, Written

TRAIN = ("calls", "stair", "aubade", "water")
DEV = ("crossing", "copper")
VERSIONS = 4

# Alternate instrumentation acts on each source score's own chair order.
ORCHESTRATE = {
    "calls": [[0, 2, 8, 8, 9, 10], [1, 0, 2, 5, 4, 3], [12, 8, 0, 9, 6, 11], [8, 1, 16, 19, 3, 7]],
    "aubade": [
        [16, 7, 18, 18, 18, 14, 15, 9],
        [12, 7, 18, 18, 18, 14, 15, 10],
        [0, 11, 18, 18, 18, 8, 10, 2],
        [5, 7, 18, 18, 18, 19, 20, 4],
    ],
    "water": [[12, 8, 9, 4, 10], [12, 0, 1, 2, 3], [12, 5, 4, 6, 17], [2, 8, 9, 13, 11]],
}


def turning():
    source = stair()
    starts = source["bars"]
    clock = tuple((72 * i, float(t)) for i, t in enumerate(starts))
    bars = tuple(Bar(72 * i, 72 * (i + 1), 3, 4, -3, "major") for i in range(len(starts) - 1))
    attacks = []
    notes = []
    for i, r in enumerate(source["notes"]):
        chair = r["chair"]
        section = REF_NAMES[source["players"][chair]["family"]]
        a, b = r["start_s"], r["start_s"] + r["duration_s"]
        ticks = np.rint(np.interp([a, b], starts, np.arange(len(starts)) * 72)).astype(int)
        x, y = (int(v) for v in ticks)
        who = Chair(section, 2 if chair == "Violin II" else 1)
        attacks.append(Attack(a, b, int(r["pitch"]), who, int(r["velocity"]), 1.0, 1.0, i))
        notes.append(Written(i, x, y, detached=r["articulation"] == "short"))
    return Score(bars, clock, tuple(attacks), tuple(notes))


def copper():
    """An independent 5/8 selection exercise with a pedal and a displaced accent."""
    roots = [45, 40, 41, 38, 43, 36, 41, 40, 45, 43, 41, 38, 45, 40, 45]
    tune = [
        (69, 72, 76),
        (71, 68, 64),
        (69, 65, 72),
        (74, 69, 65),
        (67, 71, 74),
        (72, 67, 64),
        (65, 69, 72),
        (68, 71, 76),
        (72, 76, 81),
        (79, 74, 71),
        (77, 72, 69),
        (74, 69, 65),
        (72, 69, 64),
        (68, 71, 64),
        (69, 64, 69),
    ]
    edges = np.r_[0.4, 0.4 + np.cumsum(np.repeat(np.linspace(0.32, 0.276, len(roots)), 5))]
    bars = tuple(Bar(i * 60, (i + 1) * 60, 5, 8, 0, "minor") for i in range(len(tune)))
    clock = tuple((i * 12, float(t)) for i, t in enumerate(edges))
    attacks = []
    written = []

    def add(part, b, start, d, key, v):
        i = 5 * b + start
        j = len(attacks)
        attacks.append(Attack(float(edges[i]), float(edges[i + d]), key, Chair(part), v, 1, 1, j))
        written.append(Written(j, 12 * i, 12 * (i + d), detached=d == 1))

    for k, (root, (x, y, z)) in enumerate(zip(roots, tune, strict=True)):
        add(15, k, 0, 5, root, 70)
        add(10, k, 0, 3, root + 12, 69)
        for t, p in enumerate((x - 12, y - 12, z - 12, x, y)):
            add(14, k, t, 1, p, 64 + t)
        add(4, k, 2, 3, x - 12, 65)
        add(9, k, 0, 2, y - 12, 71)
        add(9, k, 3, 2, z - 12, 70)
        if k % 4 == 0:
            add(7, k, 0, 4, root + 12 if root < 38 else root, 80)
        for t, d, p in [(0, 2, x), (2, 1, y), (3, 2, z)]:
            if k not in (0, 6, 7):
                add(12, k, t, d, p - 12, 81)
            add(8, k, t, d, p, 72)
            if k % 3 == 0:
                add(16, k, t, d, p + 12, 70)
            elif k % 3 == 1:
                add(1, k, t, d, p, 68)
    return Score(bars, clock, tuple(attacks), tuple(written))


def base(name):
    if name == "aubade":
        return miniature()[0]
    if name == "water":
        return piece()[0]
    return {"calls": calls, "stair": turning, "crossing": crossing_light, "copper": copper}[name]()


def primary_parts(name, score, version):
    if name in ORCHESTRATE:
        return ORCHESTRATE[name][version]
    if name == "stair":
        maps = [
            {},
            {8: 2, 2: 0, 5: 4, 9: 1, 10: 3, 11: 7, 0: 16, 1: 12},
            {8: 4, 1: 0, 0: 8, 5: 6, 2: 5, 3: 17, 11: 10, 9: 8},
            {8: 1, 2: 5, 1: 8, 0: 12, 9: 14, 10: 6, 11: 15, 3: 4},
        ]
        return [maps[version].get(c.section, c.section) for c in score.chairs]
    return [c.section for c in score.chairs]


def fold(p, part):
    lo, hi = PARTS[part].low, PARTS[part].high
    if part == 12:
        lo, hi = 50, 76
    if part == 13:
        lo, hi = 39, 59
    if part == 7:
        lo, hi = 38, 57
    while p > hi:
        p -= 12
    while p < lo:
        p += 12
    return p


def variant(name, version):
    source = base(name)
    roles = primary_parts(name, source, version)
    numbers = defaultdict(int)
    targets = {}
    for chair, part in zip(source.chairs, roles, strict=True):
        numbers[part] += 1
        targets[chair] = Chair(part, numbers[part])
    semitones = (0, -3, 3, 1)[version]
    speed = (1.0, 0.92, 1.08, 0.96)[version]
    seed = 621 + 61 * version + (TRAIN + DEV).index(name)
    rng = np.random.default_rng(seed)
    attacks = []
    tones = []
    written = []
    used = set()
    for note, a in source.rows():
        target = targets[a.chair]
        p = a.pitch if target.section == 18 else fold(a.pitch + semitones, target.section)
        key = (target, note.start, p)
        if key in used:
            continue
        used.add(key)
        new = replace(
            a, chair=target, pitch=p, start=a.start / speed, end=a.end / speed, source=len(attacks)
        )
        if new.part in (12, 13):
            v = str(rng.choice(list("aeiou")))
            tones.append(Tone(new.start, new.end, new.pitch, v, new.velocity))
        written.append(replace(note, attack=len(attacks)))
        attacks.append(new)
    score = Score(
        source.bars, tuple((k, t / speed) for k, t in source.clock), tuple(attacks), tuple(written)
    )
    solo = Line("T" if 13 in roles else "A", sorted(tones, key=lambda a: a.start_s))
    desks = {}
    if version == 1:
        for c in score.chairs:
            if c.section in (9, 10):
                desks[c.code] = DeskSpec(articulation="pizzicato")
    return score, {"desks": desks, "seed": seed, "solo": solo, "preset": "chamber_orchestra"}


def jobs():
    return [(piece, j) for piece in TRAIN for j in range(VERSIONS)] + [(piece, 0) for piece in DEV]
