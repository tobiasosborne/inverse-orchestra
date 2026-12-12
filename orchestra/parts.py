"""Section names are in sounding pitch. Ranges include orchestral extensions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Part:
    name: str
    short: str
    family: str
    gm: int
    clef: str
    low: int
    high: int


# The first twelve are the available Beethoven training labels.
PARTS = [
    Part("Flute", "Fl.", "Winds", 73, "treble", 59, 100),
    Part("Oboe", "Ob.", "Winds", 68, "treble", 58, 91),
    Part("Clarinet", "Cl.", "Winds", 71, "treble", 50, 96),
    Part("Bassoon", "Bsn.", "Winds", 70, "bass", 34, 76),
    Part("Horn", "Hn.", "Brass", 60, "treble", 34, 82),
    Part("Trumpet", "Tpt.", "Brass", 56, "treble", 51, 87),
    Part("Trombone", "Tbn.", "Brass", 57, "bass", 28, 77),
    Part("Timpani", "Timp.", "Percussion", 47, "bass", 36, 60),
    Part("Violin", "Vln.", "Strings", 40, "treble", 55, 105),
    Part("Viola", "Vla.", "Strings", 41, "alto", 48, 87),
    Part("Cello", "Vc.", "Strings", 42, "bass", 36, 82),
    Part("Double bass", "Cb.", "Strings", 43, "bass_8", 23, 68),
    Part("Voice", "V.", "Voices", 52, "treble", 48, 92),
    Part("Low voices", "V. low", "Voices", 53, "bass", 31, 60),
    Part("Harp", "Hp.", "Harp", 46, "treble", 48, 108),
    Part("Harp bass", "Hp. low", "Harp", 46, "bass", 23, 47),
    Part("Piccolo", "Picc.", "Winds", 72, "treble^8", 74, 108),
    Part("Tuba", "Tba.", "Brass", 58, "bass", 22, 62),
    Part("Percussion", "Perc.", "Percussion", 0, "percussion", 0, 127),
    Part("Organ", "Org.", "Organ", 19, "treble", 54, 108),
    Part("Organ bass", "Ped.", "Organ", 19, "bass", 21, 53),
]
ORDER = [16, 0, 1, 2, 3, 4, 5, 6, 17, 7, 18, 14, 15, 19, 20, 12, 13, 8, 9, 10, 11]
NTRAIN = 12
PERC = 18
REF_NAMES = {p.name: i for i, p in enumerate(PARTS)}
REF_NAMES.update(
    {
        "Contrabass": 11,
        "Violoncello": 10,
        "French Horn": 4,
        "Contrabassoon": 3,
        "Alto Trombone": 6,
        "Bass Trombone": 6,
        "Tenor Trombone": 6,
    }
)
