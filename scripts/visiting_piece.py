"""A Lantern in the Reeds, an original nocturne for wordless alto and chamber orchestra."""

import numpy as np

from experiments.cantabile import Line, Tone
from symphony.score import Attack, Bar, Chair, Score, Written

TITLE = "A Lantern in the Reeds"
SEATS = {
    "Flute": Chair(0),
    "Oboe": Chair(1),
    "Clarinet": Chair(2),
    "Bassoon": Chair(3),
    "Horn I": Chair(4),
    "Horn II": Chair(4, 2),
    "Trumpet": Chair(5),
    "Trombone": Chair(6),
    "Timpani": Chair(7),
    "Violin I": Chair(8),
    "Violin II": Chair(8, 2),
    "Viola": Chair(9),
    "Cello": Chair(10),
    "Pizzicato": Chair(10, 2),
    "Bass": Chair(11),
    "Solo": Chair(12),
    "Harp": Chair(14),
    "Harp bass": Chair(15),
}


def compose():
    # The opening third answers the first leap. Two pulses per bar
    # carry the middle section before the return in three.
    pulse = [
        0.416,
        0.409,
        0.394,
        0.387,
        0.374,
        0.387,
        0.401,
        0.465,
        0.286,
        0.266,
        0.255,
        0.292,
        0.271,
        0.250,
        0.247,
        0.305,
        0.302,
        0.279,
        0.265,
        0.255,
        0.262,
        0.275,
        0.293,
        0.367,
        0.421,
        0.416,
        0.403,
        0.460,
        0.430,
        0.426,
        0.471,
        0.540,
    ]
    dynamics = [
        47,
        50,
        53,
        60,
        67,
        65,
        58,
        51,
        60,
        64,
        69,
        62,
        69,
        74,
        78,
        71,
        73,
        78,
        80,
        85,
        89,
        87,
        81,
        69,
        54,
        51,
        46,
        43,
        47,
        51,
        46,
        39,
    ]
    bars = []
    steps = []
    for b, period in enumerate(pulse, 1):
        double = 9 <= b <= 24
        beats, unit = (6, 8) if double else (3, 4)
        key, mode = (1, "major") if b >= 29 else (-2, "major") if 16 <= b <= 22 else (-2, "minor")
        bars.append(Bar((b - 1) * 72, b * 72, beats, unit, key, mode))
        ratios = (
            [1.030, 0.974, 1.005, 1.008, 0.972, 1.011]
            if double
            else [1.035, 0.967, 1.012, 0.979, 1.0, 1.007]
        )
        if b in (8, 16, 24, 28, 32):
            ratios = [
                a * b for a, b in zip(ratios, (0.94, 0.97, 0.99, 1.0, 1.08, 1.22), strict=True)
            ]
        steps.extend([round(period * d, 6) for d in ratios])
    knots = np.r_[0.4, 0.4 + np.cumsum(steps)]
    clock = tuple((12 * i, float(t)) for i, t in enumerate(knots))
    attacks = []
    written = []
    vowels = []
    rolls = []

    def place(part, b, at, span, key, gain=0, *, short=False, rate=None):
        first = round((6 * (b - 1) + at) * 12)
        last = first + round(12 * span)
        start, end = np.interp([first, last], np.arange(len(knots)) * 12, knots)
        velocity = dynamics[b - 1] + gain
        chair = SEATS[part]
        i = len(attacks)
        attacks.append(
            Attack(float(start), float(end), int(key), chair, int(velocity), 1.0, 1.0, i)
        )
        written.append(Written(i, first, last, detached=short))
        if rate:
            rolls.append([chair.code, first, int(key), rate])

    def phrase(part, b, melody, gain=0, short=False):
        at = 0
        for key, d in melody:
            if key:
                place(part, b, at, d, key, gain + (2 if at == 0 else 0), short=short and d <= 1)
            at += d
        if at != 6:
            raise ValueError((part, b))

    def sing(b, melody, vowels_in, gain=0, *, air=False, close=None, swell=0):
        at = 0
        count = 0
        for key, d in melody:
            if key:
                place("Solo", b, at, d, key, gain + 7 + (2 if at == 0 else 0))
                vowels.append(
                    {
                        "vowel": vowels_in[count % len(vowels_in)],
                        "breath": air and count == 0,
                        "end_vowel": close if d >= 2 else None,
                        "end_velocity": int(attacks[-1].velocity + swell) if d >= 2 else None,
                    }
                )
                count += 1
            at += d
        if at != 6:
            raise ValueError(("Solo", b))

    # From the low D to B-flat, then a short lift to let the reeds answer.
    sing(3, [(55, 1), (62, 2), (58, 2), (57, 1)], "uoae", air=True, swell=4)
    sing(4, [(57, 1), (60, 1), (65, 3), (63, 1)], "oaaa", close="e")
    sing(5, [(62, 2), (58, 1), (65, 2), (62, 1)], "oiae", swell=-2)
    sing(6, [(63, 3), (60, 2), (58, 1)], "aou")
    sing(7, [(57, 2), (55, 1), (54, 2), (57, 1)], "eoua", swell=-3)
    sing(8, [(50, 4), (0, 2)], "o", close="u", swell=-9)

    sing(13, [(0, 1), (62, 1), (62, 1), (67, 2), (65, 1)], "oeaa", air=True)
    sing(14, [(60, 2), (57, 1), (60, 1), (65, 2)], "eioa")
    sing(15, [(62, 2), (65, 1), (70, 2), (69, 1)], "aoae")
    sing(16, [(67, 1), (65, 1), (63, 1), (60, 2), (0, 1)], "eaou", swell=-8)

    sing(17, [(58, 1), (65, 2), (62, 2), (60, 1)], "uoae", air=True)
    sing(18, [(58, 2), (62, 1), (67, 3)], "oea", swell=5)
    sing(19, [(70, 3), (67, 2), (63, 1)], "aae")
    sing(20, [(65, 2), (69, 1), (72, 2), (0, 1)], "oaa")
    sing(21, [(74, 3), (72, 1), (70, 2)], "aae", -3, air=True, close="a", swell=2)
    sing(22, [(67, 1), (70, 2), (69, 1), (67, 2)], "aoae", -2)
    sing(23, [(67, 2), (63, 1), (62, 1), (60, 2)], "oeau")
    sing(24, [(57, 1), (54, 3), (0, 2)], "eu", swell=-12)

    sing(25, [(55, 1), (62, 2), (58, 2), (57, 1)], "uoae", air=True)
    sing(26, [(55, 3), (51, 2), (55, 1)], "oau", swell=-3)
    sing(27, [(60, 2), (58, 1), (57, 3)], "aeo")
    sing(28, [(54, 4), (0, 2)], "e", close="u", swell=-7)
    sing(29, [(55, 1), (62, 2), (59, 2), (57, 1)], "uooe", air=True)
    sing(30, [(55, 1), (59, 1), (64, 3), (62, 1)], "oaai", swell=-3)
    sing(31, [(60, 2), (57, 1), (54, 2), (57, 1)], "eouo")
    sing(32, [(55, 6)], "o", close="u", swell=-13)

    # Bass, inner part and two treble voices. The octave above the
    # bass belongs to the cello unless the bassoon takes the line.
    chords = [
        (31, 50, 58, 69),
        (31, 51, 58, 62),
        (31, 50, 58, 67),
        (33, 53, 60, 69),
        (34, 53, 62, 70),
        (36, 55, 63, 70),
        (38, 57, 60, 67),
        (38, 54, 60, 69),
        (31, 55, 62, 70),
        (39, 55, 58, 67),
        (36, 55, 63, 69),
        (38, 54, 57, 69),
        (34, 55, 62, 70),
        (36, 53, 57, 69),
        (38, 53, 58, 70),
        (29, 57, 63, 72),
        (34, 53, 62, 70),
        (31, 55, 62, 70),
        (39, 55, 58, 70),
        (29, 57, 63, 72),
        (34, 53, 65, 74),
        (39, 55, 62, 70),
        (36, 55, 63, 67),
        (38, 54, 60, 69),
        (31, 50, 58, 62),
        (31, 51, 58, 67),
        (36, 55, 63, 69),
        (38, 54, 60, 69),
        (31, 50, 59, 67),
        (36, 52, 55, 67),
        (38, 57, 60, 66),
        (31, 50, 59, 67),
    ]
    for b, (root, middle, second, top) in enumerate(chords, 1):
        if b not in (2, 4, 8, 11, 14, 23, 26, 27, 28, 30):
            place("Bass", b, 0, 6 if b not in (9, 10, 12, 13, 15, 16) else 2, root, -12)
        if b in (1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 25, 26, 29, 30, 31, 32):
            place("Pizzicato", b, 0, 1.5, root + 12, 1)
            if 9 <= b <= 16:
                place("Pizzicato", b, 3, 1, middle, -6)
        if b in (5, 6, 7, 17, 18, 19, 20, 21, 22, 23, 24, 32):
            place("Cello", b, 0, 6, root + 12, -8)
        if b in (1, 2, 3, 4, 5, 6, 7, 8, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 29, 30, 31, 32):
            at = 1 if b in (1, 25) else 0
            place("Viola", b, at, 6 - at, middle, -7)
        if 9 <= b <= 16:
            for j in (0, 1.5, 3, 4.5):
                place("Viola", b, j, 1.5, middle if j in (0, 3) else second, -13, short=True)
            for j in (1, 2, 4, 5):
                place("Violin II", b, j, 1, second if j in (1, 4) else top, -14, short=True)
        if b in (2, 3, 4, 5, 6, 7, 17, 18, 19, 20, 21, 22, 23, 24, 26, 29, 30, 31, 32):
            at = 3 if b in (2, 26, 29) else 0
            place("Violin II", b, at, 6 - at, second, -10)
        if b in (
            1,
            2,
            3,
            4,
            5,
            6,
            8,
            10,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            23,
            24,
            25,
            26,
            29,
            30,
            31,
            32,
        ):
            place("Harp bass", b, 0, 5 if b != 32 else 6, root + 12 if root < 36 else root, -1)
            arpeggio = (middle + 12, second + 12, top + 12)
            if b in (1, 2, 8, 25, 26):
                place("Harp", b, 1, 1, arpeggio[0], 3)
                place("Harp", b, 2, 1.5, arpeggio[1], 1)
                place("Harp", b, 3.5, 2.5, arpeggio[2], -4)
            elif b == 32:
                for key in (55, 59, 62, 67):
                    place("Harp", b, 0, 6, key, -2)
            else:
                for j, k in enumerate((0, 1, 2, 1)):
                    place("Harp", b, j * 1.5, 1.5, arpeggio[k], (-5, -8, -2, -10)[j])

    # The first horn and clarinet pass the call to the alto.
    winds = {
        "Horn I": {
            1: [(62, 2), (58, 2), (55, 2)],
            2: [(55, 4), (0, 2)],
            5: [(58, 3), (62, 2), (0, 1)],
            6: [(60, 4), (58, 2)],
            7: [(57, 3), (54, 3)],
            8: [(50, 4), (0, 2)],
            15: [(58, 3), (62, 3)],
            16: [(63, 3), (60, 2), (0, 1)],
            17: [(65, 3), (62, 2), (58, 1)],
            18: [(62, 4), (0, 2)],
            19: [(63, 3), (67, 3)],
            20: [(65, 3), (63, 3)],
            21: [(62, 3), (65, 3)],
            22: [(67, 3), (63, 3)],
            23: [(60, 3), (58, 2), (0, 1)],
            24: [(57, 2), (54, 3), (0, 1)],
            29: [(62, 2), (59, 2), (55, 2)],
            30: [(55, 4), (0, 2)],
            32: [(55, 6)],
        },
        "Clarinet": {
            2: [(0, 1), (58, 1), (62, 2), (67, 1), (65, 1)],
            3: [(62, 3), (0, 3)],
            4: [(0, 4), (60, 1), (63, 1)],
            5: [(62, 2), (65, 2), (70, 2)],
            7: [(67, 2), (64, 1), (66, 3)],
            8: [(62, 2), (57, 1), (54, 2), (0, 1)],
            9: [(0, 3), (62, 1), (58, 1), (55, 1)],
            10: [(58, 2), (63, 1), (67, 2), (65, 1)],
            11: [(63, 1), (60, 1), (57, 1), (55, 2), (0, 1)],
            12: [(54, 2), (57, 1), (62, 2), (0, 1)],
            14: [(60, 2), (65, 1), (69, 2), (67, 1)],
            15: [(65, 1), (62, 1), (58, 1), (53, 2), (0, 1)],
            18: [(0, 3), (62, 1), (67, 1), (70, 1)],
            19: [(70, 2), (67, 1), (63, 3)],
            21: [(65, 2), (70, 1), (74, 3)],
            22: [(70, 2), (63, 1), (67, 3)],
            25: [(0, 3), (62, 1), (58, 1), (57, 1)],
            26: [(55, 3), (0, 3)],
            28: [(0, 3), (57, 2), (54, 1)],
            29: [(55, 3), (0, 3)],
            30: [(0, 1), (60, 1), (64, 2), (67, 2)],
            31: [(66, 2), (62, 1), (57, 3)],
            32: [(59, 4), (0, 2)],
        },
        "Oboe": {
            3: [(0, 4), (70, 2)],
            4: [(69, 3), (67, 1), (65, 2)],
            6: [(67, 2), (70, 1), (72, 2), (70, 1)],
            7: [(69, 4), (0, 2)],
            10: [(75, 1), (72, 1), (70, 1), (67, 2), (0, 1)],
            11: [(0, 1), (67, 1), (69, 1), (72, 2), (75, 1)],
            12: [(74, 3), (69, 2), (0, 1)],
            13: [(70, 3), (67, 2), (65, 1)],
            14: [(65, 3), (0, 3)],
            16: [(0, 3), (72, 1), (69, 1), (65, 1)],
            17: [(70, 3), (74, 3)],
            18: [(74, 3), (70, 2), (0, 1)],
            20: [(69, 2), (72, 1), (75, 3)],
            21: [(74, 4), (0, 2)],
            22: [(75, 3), (74, 2), (70, 1)],
            23: [(72, 4), (0, 2)],
            27: [(0, 3), (69, 2), (67, 1)],
            28: [(66, 4), (0, 2)],
            31: [(69, 3), (66, 2), (0, 1)],
            32: [(67, 5), (0, 1)],
        },
        "Flute": {
            6: [(0, 4), (79, 2)],
            7: [(81, 2), (79, 1), (78, 2), (74, 1)],
            9: [(74, 1), (70, 1), (67, 1), (70, 2), (74, 1)],
            10: [(79, 2), (77, 1), (75, 2), (0, 1)],
            11: [(0, 3), (75, 1), (72, 1), (69, 1)],
            12: [(74, 1), (78, 1), (81, 1), (86, 2), (0, 1)],
            15: [(77, 1), (74, 1), (70, 1), (74, 1), (77, 1), (82, 1)],
            16: [(81, 3), (0, 3)],
            19: [(0, 3), (79, 1), (82, 1), (87, 1)],
            20: [(84, 3), (81, 3)],
            21: [(82, 3), (86, 2), (84, 1)],
            22: [(82, 2), (79, 1), (75, 2), (0, 1)],
            30: [(76, 2), (72, 1), (67, 3)],
            31: [(69, 2), (74, 1), (78, 2), (0, 1)],
            32: [(79, 5), (0, 1)],
        },
        "Bassoon": {
            2: [(43, 3), (46, 3)],
            4: [(45, 4), (0, 2)],
            6: [(48, 4), (0, 2)],
            7: [(50, 3), (57, 2), (0, 1)],
            9: [(43, 2), (50, 1), (55, 2), (0, 1)],
            10: [(51, 2), (46, 1), (43, 2), (0, 1)],
            11: [(48, 2), (55, 1), (57, 1), (55, 1), (51, 1)],
            12: [(50, 2), (54, 1), (57, 2), (0, 1)],
            13: [(46, 2), (50, 1), (55, 3)],
            14: [(48, 2), (53, 1), (57, 2), (0, 1)],
            15: [(50, 3), (46, 3)],
            16: [(41, 4), (0, 2)],
            18: [(43, 3), (46, 1), (50, 2)],
            20: [(41, 3), (48, 3)],
            21: [(46, 4), (0, 2)],
            23: [(48, 2), (51, 1), (55, 3)],
            24: [(50, 4), (0, 2)],
            26: [(43, 3), (51, 3)],
            27: [(48, 3), (51, 1), (55, 2)],
            28: [(50, 4), (0, 2)],
            30: [(48, 4), (0, 2)],
            32: [(43, 5), (0, 1)],
        },
    }
    for instrument, passages in winds.items():
        level = {"Flute": -11, "Oboe": -12, "Bassoon": -6, "Horn I": -7, "Clarinet": -6}[instrument]
        for b, tune in passages.items():
            phrase(instrument, b, tune, 0 if b <= 2 else level, short=9 <= b <= 16)

    # A cantilena above the rocking middle parts, then a short, bright crest.
    violin = {
        2: [(0, 4), (74, 2)],
        3: [(70, 2), (69, 1), (67, 3)],
        4: [(65, 2), (69, 2), (72, 2)],
        5: [(74, 3), (77, 2), (74, 1)],
        6: [(75, 2), (74, 1), (72, 2), (70, 1)],
        7: [(69, 2), (67, 1), (66, 3)],
        8: [(62, 4), (0, 2)],
        9: [(67, 1), (70, 1), (74, 1), (79, 2), (74, 1)],
        10: [(75, 2), (72, 1), (70, 2), (67, 1)],
        11: [(69, 1), (72, 1), (75, 1), (79, 2), (75, 1)],
        12: [(74, 2), (69, 1), (66, 3)],
        13: [(67, 1), (70, 1), (74, 1), (79, 2), (77, 1)],
        14: [(77, 2), (72, 1), (69, 2), (65, 1)],
        15: [(70, 2), (74, 1), (77, 3)],
        16: [(75, 1), (72, 1), (69, 1), (65, 2), (0, 1)],
        17: [(77, 3), (74, 2), (70, 1)],
        18: [(74, 3), (79, 3)],
        19: [(82, 2), (79, 1), (75, 3)],
        20: [(81, 3), (84, 2), (81, 1)],
        21: [(86, 3), (84, 1), (82, 2)],
        22: [(79, 1), (82, 2), (79, 1), (75, 2)],
        23: [(79, 2), (75, 1), (74, 1), (72, 2)],
        24: [(69, 2), (66, 3), (0, 1)],
        26: [(0, 3), (70, 3)],
        27: [(67, 2), (63, 1), (60, 3)],
        29: [(67, 2), (71, 1), (74, 3)],
        30: [(76, 3), (72, 1), (67, 2)],
        31: [(69, 2), (72, 1), (69, 2), (66, 1)],
        32: [(67, 6)],
    }
    for b, tune in violin.items():
        phrase("Violin I", b, tune, -7 if 9 <= b <= 12 else -11, short=9 <= b <= 14)
    for b, tune in {
        2: [(43, 6)],
        3: [(43, 3), (46, 1), (50, 2)],
        4: [(45, 3), (48, 2), (53, 1)],
        8: [(50, 3), (45, 2), (0, 1)],
        12: [(50, 2), (54, 1), (57, 3)],
        13: [(58, 3), (55, 3)],
        14: [(53, 3), (57, 3)],
        15: [(58, 2), (53, 1), (50, 3)],
        16: [(41, 3), (48, 2), (0, 1)],
        25: [(43, 4), (46, 2)],
        26: [(51, 3), (46, 1), (43, 2)],
        27: [(48, 4), (51, 2)],
        28: [(50, 4), (0, 2)],
        29: [(43, 6)],
        30: [(48, 4), (52, 2)],
        31: [(50, 3), (45, 3)],
    }.items():
        phrase("Cello", b, tune, -5)

    for b, p in {
        5: 53,
        6: 55,
        7: 50,
        15: 53,
        16: 57,
        17: 53,
        18: 55,
        19: 58,
        20: 57,
        21: 53,
        22: 58,
        23: 55,
        24: 50,
        29: 50,
        32: 50,
    }.items():
        place("Horn II", b, 0, 4 if b in (7, 16, 19, 24) else 6, p, -12)
    for b, p in {17: 65, 19: 70, 20: 69, 21: 74, 22: 70, 23: 67}.items():
        place("Trumpet", b, 0, 3 if b in (17, 19, 23) else 5, p, -18)
    for b, p in {17: 46, 19: 51, 20: 53, 21: 46, 22: 51, 23: 48, 24: 50}.items():
        place("Trombone", b, 0, 4 if b == 24 else 6, p, -18)
    for b, j, p, d, rate in [
        (7, 3, 38, 3, None),
        (12, 0, 38, 3, None),
        (16, 3, 41, 3, 11.0),
        (17, 0, 46, 5, None),
        (19, 0, 46, 4, None),
        (20, 3, 41, 3, 11.8),
        (21, 0, 46, 6, None),
        (24, 0, 38, 5, 10.7),
        (32, 0, 43, 5, None),
    ]:
        place("Timpani", b, j, d, p, -8, rate=rate)

    score = Score(tuple(bars), clock, tuple(attacks), tuple(written))
    return score, {
        "vowels": vowels,
        "rolls": rolls,
        "seed": 719,
        "duration": round(clock[-1][1] + 4.0, 6),
    }


def arrangement(score, book):
    """Expand only the new score's own vowel and percussion instructions."""
    from symphony.performance import DeskSpec

    ordered = sorted(
        (a for _, a in score.rows() if a.chair == SEATS["Solo"]), key=lambda a: a.start
    )
    vocal = Line(
        "A",
        [
            Tone(a.start, a.end, a.pitch, velocity=a.velocity, **k)
            for a, k in zip(ordered, book["vowels"], strict=True)
        ],
    )
    rolls = {(c, t, p): rate for c, t, p, rate in book["rolls"]}
    desk = {SEATS["Pizzicato"].code: DeskSpec(section_size=1, articulation="pizzicato")}
    return {
        "solo": vocal,
        "rolls": rolls,
        "desks": desk,
        "seed": book["seed"],
        "preset": "chamber_orchestra",
    }
