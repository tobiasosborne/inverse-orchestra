"""Supplemental teaching arrangements with one extra desk at selected unisons."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from orchestra.parts import PARTS
from symphony.score import Chair

from .music import variant

# Neither the development nor the reserved score can enter this supplement.
STUDIES = (
    ("calls", 0),
    ("calls", 2),
    ("stair", 0),
    ("stair", 3),
    ("aubade", 0),
    ("aubade", 1),
    ("water", 0),
    ("water", 2),
)
COLOR = {
    0: (8, 1, 16),
    1: (8, 0, 2),
    2: (8, 1, 9),
    3: (10, 4, 6),
    4: (9, 10, 6),
    5: (4, 8, 2),
    6: (3, 4, 10),
    7: (10, 11, 15),
    8: (1, 0, 2),
    9: (4, 10, 3),
    10: (3, 4, 9),
    11: (7, 3, 17),
    12: (8, 4, 2),
    13: (6, 3, 9),
    14: (8, 9, 2),
    15: (10, 11, 7),
    16: (0, 8, 14),
    17: (11, 6, 3),
    19: (5, 8, 14),
    20: (15, 11, 6),
}


def double(work, version):
    if (work, version) not in STUDIES:
        raise ValueError("An undeclared study")
    score, cfg = variant(work, version)
    seed = 1191 + 77 * STUDIES.index((work, version))
    rng = np.random.default_rng(seed)
    attacks = list(score.attacks)
    notes = list(score.notes)
    occupied = defaultdict(set)
    last = {}
    for n, a in score.rows():
        occupied[n.start, a.pitch].add(a.part)
    added = {}
    for n, a in sorted(score.rows(), key=lambda row: row[0].start):
        if a.part not in COLOR or rng.random() > 0.64:
            continue
        phrase = n.start // (3 * 72)
        key = a.chair, phrase
        if key not in added:
            added[key] = rng.permutation(COLOR[a.part]).tolist()
        for k in added[key]:
            if k in occupied[n.start, a.pitch] or not PARTS[k].low <= a.pitch <= PARTS[k].high:
                continue
            if last.get(k, 0) > n.start:
                continue
            occupied[n.start, a.pitch].add(k)
            last[k] = n.stop
            chair = Chair(k, 3)
            notes.append(replace(n, attack=len(attacks)))
            attacks.append(
                replace(
                    a,
                    chair=chair,
                    source=len(attacks),
                    velocity=int(np.clip(a.velocity + rng.integers(-12, 10), 34, 104)),
                )
            )
            break
    return replace(score, attacks=tuple(attacks), notes=tuple(notes)), {**cfg, "seed": seed}
