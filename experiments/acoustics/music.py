"""Three original scores for the acoustic transfer experiment.

All sequences are written here in concert MIDI pitch and eighth notes.
A negative pitch marks a short articulation. Zero is a rest.
"""

import numpy as np

from symphony.score import PPQ, Attack, Bar, Chair, Score, Written

FLUTE = Chair(0, 1)
REED = Chair(2, 1)
FIRST = Chair(8, 1)
SECOND = Chair(8, 2)
VIOLA = Chair(9, 1)
CELLO = Chair(10, 1)
HORN = Chair(4, 1)
PLAYERS = (FLUTE, REED, FIRST, SECOND, VIOLA, CELLO)
STEP = PPQ // 2


class _Piece:
    def __init__(self, meter, tempi, fifths, mode="major"):
        n, d = meter
        self.span = PPQ * 4 * n // d
        self.bars = tuple(
            Bar(i * self.span, (i + 1) * self.span, n, d, fifths, mode) for i in range(len(tempi))
        )
        self.seconds = 0.28 + np.r_[0, np.cumsum([60 * (4 * n / d) / bpm for bpm in tempi])]
        self.grid = self.span * np.arange(len(tempi) + 1)
        self.notes = []

    def line(self, bar, chair, pattern, level):
        pos = bar * self.span
        for item in pattern:
            pitch, length = item if isinstance(item, tuple) else (item, 1)
            end = pos + length * STEP
            if pitch:
                accent = (5 if pos % self.span == 0 else 0) + (2 if pitch < 0 else 0)
                self.notes.append((pos, end, chair, abs(pitch), int(level + accent), pitch < 0))
            pos = end
        if pos != (bar + 1) * self.span:
            raise ValueError(f"Incomplete phrase in measure {bar + 1}, {chair.code}")

    def score(self):
        attacks, notes = [], []
        for start, end, chair, pitch, velocity, detached in sorted(self.notes):
            a, b = np.interp([start, end], self.grid, self.seconds)
            attack = Attack(float(a), float(b), pitch, chair, velocity, 1.0, 1.0)
            notes.append(Written(len(attacks), start, end, detached=detached))
            attacks.append(attack)
        knots = tuple((int(x), float(y)) for x, y in zip(self.grid, self.seconds, strict=True))
        return Score(self.bars, knots, tuple(attacks), tuple(notes))


def calls():
    """The fitting passage. Six solo entries and a short tutti cadence."""
    song = _Piece((4, 4), [112, 114, 116, 118, 116, 112, 114, 114, 108, 94], 1)
    solos = (
        [(-74, 1), 76, (79, 2), 83, 81, -79, 0],
        [(67, 2), 71, -74, 76, (69, 2), 0],
        [67, 71, 74, 79, (83, 2), -81, 0],
        [(62, 2), 66, 69, -74, 71, -69, 0],
        [59, -62, -64, 67, (71, 3), 0],
        [(43, 3), 50, 55, 59, -62, 0],
    )
    for i, (chair, melody) in enumerate(zip(PLAYERS, solos, strict=True)):
        song.line(i, chair, melody, 74 + 4 * (i % 3))
    # Interlocking F-sharp and E passing tones against the G major return.
    for bar, (root, a, b, c) in enumerate(
        [(40, 55, 59, 64), (48, 55, 60, 64), (38, 54, 60, 62), (43, 55, 59, 62)], 6
    ):
        final = bar == 9
        v = 74 if final else 77 + 4 * (bar - 6)
        song.line(
            bar,
            CELLO,
            [(root, 6), (0, 2)] if final else [(root, 3), root + 7, (root + 12, 3), 0],
            v,
        )
        song.line(bar, VIOLA, [(a, 6), (0, 2)] if final else [0, -a, 0, -a, 0, -a, 0, -a], v - 8)
        song.line(bar, SECOND, [(b, 6), (0, 2)] if final else [(b, 2), c, b, (c, 2), b, c], v - 4)
        song.line(
            bar,
            FIRST,
            [(c + 5, 6), (0, 2)] if final else [(c + 12, 3), b + 12, (a + 12, 2), c + 12, b + 12],
            v,
        )
        song.line(
            bar,
            FLUTE,
            [(79, 4), (0, 4)] if final else [(0, 2), (a + 24, 2), -c - 12, -b - 12, a + 12, b + 12],
            v - 10,
        )
        song.line(
            bar, REED, [(b + 12, 5), (0, 3)] if final else [(a + 12, 3), 0, (b + 12, 3), 0], v - 6
        )
    return song.score()


def answers():
    """Held-out passage. A waltz in E-flat with reversed instrumental roles."""
    song = _Piece((3, 4), [96, 99, 102, 100, 98, 94, 91, 78], -3)
    chords = [
        (39, 58, 63, 67),
        (43, 58, 62, 67),
        (44, 56, 60, 63),
        (46, 58, 62, 65),
        (48, 55, 60, 63),
        (41, 56, 60, 65),
        (46, 56, 62, 65),
        (39, 55, 58, 63),
    ]
    melody = (
        [67, 70, (75, 2), 74, 72],
        [(70, 3), 67, -65, -63],
        [(68, 2), 72, 75, 79, 80],
        [(77, 2), 74, -72, (70, 2)],
        [(75, 3), 79, 74, 72],
        [(68, 2), 65, 67, 68, 72],
        [70, 72, 74, 77, (74, 2)],
        [(75, 5), 0],
    )
    for i, ((root, a, b, c), phrase) in enumerate(zip(chords, melody, strict=True)):
        v = (62, 68, 78, 72, 82, 74, 80, 61)[i]
        song.line(
            i,
            CELLO,
            [(root, 4), (0, 2)] if i == 7 else [(root, 2), root + 7, root + 12, -root - 7, 0],
            v,
        )
        song.line(i, VIOLA, [(a, 2), (b, 2), (a, 2)] if i < 7 else [(a, 5), 0], v - 4)
        song.line(i, SECOND, [(b + 12, 3), 0, -c - 12, 0] if i < 7 else [(b + 12, 5), 0], v)
        song.line(i, FIRST, [(c + 12, 2), (b + 12, 4)] if i < 7 else [(c + 12, 6)], v - 5)
        song.line(i, REED, phrase if i % 4 < 2 else [(a + 12, 3), (b + 12, 3)], v + 3)
        song.line(i, FLUTE, phrase if i % 4 >= 2 else [(0, 2), -c - 12, 0, (b + 12, 2)], v - 2)
    return song.score()


def crossing_light():
    """A fresh miniature in three eight-bar phrases, adding a new horn desk."""
    tempi = [
        88,
        90,
        92,
        94,
        96,
        98,
        96,
        86,
        99,
        102,
        104,
        108,
        108,
        104,
        99,
        92,
        95,
        98,
        101,
        103,
        98,
        92,
        83,
        68,
    ]
    song = _Piece((6, 8), tempi, -1, "minor")
    # D minor. The cello's two dotted beats and the viola's offbeat
    # responses continue under a succession of different soloists.
    sequence = [
        (38, 57, 62, 65),
        (36, 55, 60, 64),
        (34, 53, 58, 62),
        (41, 57, 60, 65),
        (43, 55, 58, 62),
        (38, 53, 57, 62),
        (45, 52, 57, 61),
        (38, 53, 57, 62),
        (41, 57, 60, 65),
        (40, 55, 60, 64),
        (38, 57, 62, 65),
        (34, 53, 58, 62),
        (43, 55, 58, 62),
        (41, 53, 57, 60),
        (40, 52, 58, 62),
        (45, 52, 57, 61),
        (38, 53, 57, 62),
        (43, 55, 58, 62),
        (41, 53, 57, 60),
        (36, 55, 60, 64),
        (34, 53, 58, 62),
        (43, 55, 58, 62),
        (45, 52, 57, 61),
        (38, 54, 57, 62),
    ]
    cantus = [
        [0, 69, 72, (74, 2), 77],
        [(76, 2), 74, (72, 2), 67],
        [(70, 3), 69, 67, 65],
        [(69, 2), 65, (72, 3)],
        [(74, 3), 79, 77, 74],
        [72, 69, 65, (62, 2), 64],
        [65, 67, 69, (73, 2), 76],
        [(74, 4), 0, 0],
        [77, 79, 81, (84, 2), 81],
        [(79, 2), 76, -72, 74, 76],
        [77, -74, 72, 69, 72, 74],
        [(70, 3), (65, 2), 67],
        [70, 72, 74, (79, 2), 74],
        [72, 69, 65, (69, 2), 72],
        [(74, 2), 76, 77, 76, 74],
        [(73, 4), 0, 0],
        [0, 69, 72, (74, 2), 77],
        [79, 77, 74, (70, 2), 67],
        [69, 72, 77, (81, 2), 79],
        [(76, 2), 74, 72, 67, 64],
        [(65, 3), 70, 69, 65],
        [67, 70, 74, 79, 77, 74],
        [(73, 3), 69, 73, 76],
        [(74, 6)],
    ]
    levels = [
        54,
        58,
        62,
        64,
        69,
        64,
        65,
        57,
        72,
        74,
        76,
        78,
        82,
        77,
        80,
        72,
        74,
        78,
        83,
        88,
        82,
        76,
        69,
        52,
    ]
    for i, ((root, a, b, c), tune, v) in enumerate(zip(sequence, cantus, levels, strict=True)):
        solo = REED if i < 4 else FIRST if i < 8 else FLUTE if i < 16 else FIRST
        song.line(i, solo, tune, v + 4)
        if i == 23:
            for chair, pitch in (
                (REED, 66),
                (SECOND, 69),
                (VIOLA, 57),
                (CELLO, 38),
                (HORN, 50),
                (FLUTE, 81),
            ):
                song.line(i, chair, [(pitch, 6)], v - 7)
            continue
        song.line(
            i,
            CELLO,
            [(root, 3), -root - 7, 0, -root - 12] if i % 4 != 3 else [(root, 3), (root + 7, 3)],
            v - 1,
        )
        song.line(i, VIOLA, [0, -a, -b, 0, -a, -b] if i % 4 < 2 else [(a, 3), (b, 3)], v - 8)
        song.line(i, SECOND, [(c, 3), (b, 3)] if i < 8 else [b, c, b, a, b, c], v - 9)
        if solo != FIRST:
            song.line(
                i,
                FIRST,
                [(a + 12, 3), (c + 12, 3)] if i < 8 else [(c + 12, 2), b + 12, (a + 12, 3)],
                v - 8,
            )
        if solo != REED:
            song.line(
                i, REED, [(a + 12, 2), 0, (b + 12, 2), 0] if i % 2 else [(b + 12, 5), 0], v - 9
            )
        if solo != FLUTE and i >= 4:
            echo = [(0, 3), a + 24, b + 24, c + 24] if i % 2 == 0 else [(c + 24, 3), (0, 3)]
            song.line(i, FLUTE, echo, v - 13)
        if i >= 8 and i % 4 in (0, 2, 3):
            song.line(i, HORN, [(root + 12, 3), (a, 3)], v - 13)
    return song.score()
