"""Spelling and the written-to-sounding intervals of an orchestral edition."""

from dataclasses import dataclass
from functools import lru_cache

from orchestra.parts import PERC
from symphony.score import Chair

STEPS = "CDEFGAB"
NATURALS = (0, 2, 4, 5, 7, 9, 11)
SHARPS = "FCGDAEB"
FLATS = "BEADGCF"
CLEFS = {
    "treble": ("G", 2),
    "bass": ("F", 4),
    "alto": ("C", 3),
    "percussion": ("percussion", None),
}


def key_tonic(fifths, mode):
    """Return a key's tonic as a diatonic step index and pitch class."""
    relative = mode == "minor"
    return (4 * fifths + (5 if relative else 0)) % 7, (7 * fifths + (9 if relative else 0)) % 12


@lru_cache(maxsize=4096)
def spell_concert(pitch, fifths=0, mode="major"):
    """Spell a MIDI pitch as `(step, alter, octave)` in a concert key."""
    if type(pitch) is not int or not 0 <= pitch <= 127:
        raise ValueError(f"Invalid sounding MIDI pitch {pitch}")
    if type(fifths) is not int or not -7 <= fifths <= 7 or mode not in ("major", "minor"):
        raise ValueError(f"Invalid concert key {fifths}, {mode}")

    tonic_step, tonic_pc = key_tonic(fifths, mode)
    leading = (tonic_step - 1) % 7 if mode == "minor" and pitch % 12 == (tonic_pc - 1) % 12 else -1
    candidates = []
    for i, (step, natural) in enumerate(zip(STEPS, NATURALS, strict=True)):
        alter = (pitch - natural + 6) % 12 - 6
        if abs(alter) > 2:
            continue
        signature = int(step in SHARPS[: max(0, fifths)]) - int(step in FLATS[: max(0, -fifths)])
        direction = alter < signature if fifths >= 0 else alter > signature
        cost = (
            4 * abs(alter - signature) + abs(alter) + 2 * (abs(alter) == 2) - 3 * (i == leading),
            direction,
            i,
        )
        candidates.append((cost, (step, alter, (pitch - alter) // 12 - 1)))
    return min(candidates)[1]


@dataclass(frozen=True)
class Transposition:
    """MusicXML intervals from written to sounding pitch.

    `diatonic` and `chromatic` describe the interval within an octave.
    `octave_change` describes any octave displacement independently.
    """

    label: str = ""
    diatonic: int = 0
    chromatic: int = 0
    octave_change: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.label, str)
            or type(self.diatonic) is not int
            or type(self.chromatic) is not int
            or type(self.octave_change) is not int
            or abs(self.diatonic) > 6
            or abs(self.chromatic) > 11
            or abs(12 * self.diatonic - 7 * self.chromatic) > 12
            or abs(self.octave_change) > 2
        ):
            raise ValueError(f"Invalid instrument transposition {self!r}")

    @property
    def semitones(self):
        return self.chromatic + 12 * self.octave_change

    def signature(self, fifths):
        """Return written fifths and any enharmonic shift in letter names."""
        written = fifths + 12 * self.diatonic - 7 * self.chromatic
        common = written
        while common > 7:
            common -= 12
        while common < -7:
            common += 12
        return common, (written - common) // 12

    def spell(self, pitch, fifths, mode, *, spelling=None):
        """Transpose the concert letter as well as the sounding pitch."""
        step, _, octave = spelling or spell_concert(pitch, fifths, mode)
        _, enharmonic = self.signature(fifths)
        diatonic = 7 * (octave - self.octave_change) + STEPS.index(step)
        written_octave, written_step = divmod(diatonic - self.diatonic + enharmonic, 7)
        written_midi = pitch - self.semitones
        alter = written_midi - 12 * (written_octave + 1) - NATURALS[written_step]
        # A rare extreme accidental may follow an enharmonic signature change.
        # Respelling that pitch alone preserves the sounding pitch in both formats.
        if abs(alter) > 2:
            key, _ = self.signature(fifths)
            return _spell_any_octave(written_midi, key, mode)
        return STEPS[written_step], alter, written_octave


def _spell_any_octave(pitch, fifths, mode):
    reference = 60 + pitch % 12
    step, alter, octave = spell_concert(reference, fifths, mode)
    return step, alter, octave + (pitch - reference) // 12


CONCERT = Transposition()
_B_FLAT = Transposition("in B♭", -1, -2)
_DEFAULTS = {
    "Clarinet": _B_FLAT,
    "Horn": Transposition("in F", -4, -7),
    "Trumpet": _B_FLAT,
    "Double bass": Transposition(octave_change=-1),
    "Piccolo": Transposition(octave_change=1),
}


def transposition(chair, written, overrides=None):
    if chair is None or not written:
        return CONCERT
    override = overrides.get(chair) if overrides is not None else None
    return override if override is not None else _DEFAULTS.get(chair.part.name, CONCERT)


def check_transpositions(chairs, overrides):
    if overrides is None:
        return
    for chair, interval in overrides.items():
        if (
            not isinstance(chair, Chair)
            or chair not in chairs
            or not isinstance(interval, Transposition)
            or chair.section == PERC
        ):
            raise ValueError(f"Invalid player transposition override for {chair}")


def part_clef(chair):
    # Octave transposition belongs to the instrument. A plain clef keeps literal
    # concert pitches in the score and conventional staff positions in the parts.
    return "treble" if chair is None else chair.part.clef.split("_")[0].split("^")[0]


def part_name(chair):
    return chair.label if chair is not None else "Tacet"


def part_id(chair):
    return chair.code if chair is not None else "TACET"


def short_name(chair):
    if chair is None:
        return "Tacet"
    suffix = chair.label.removeprefix(chair.part.name)
    return chair.part.short + suffix


def midi_routes(chairs):
    """Allocate distinct MIDI port/channel pairs, reserving channel 10 for drums."""
    pitched = drums = 0
    for chair in chairs:
        if chair.section == PERC:
            yield chair, drums, 9
            drums += 1
        else:
            port, channel = divmod(pitched, 15)
            yield chair, port, channel + (channel >= 9)
            pitched += 1
