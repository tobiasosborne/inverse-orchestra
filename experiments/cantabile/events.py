"""One monophonic part at concert pitch and one independent player's controls."""

from dataclasses import dataclass
from itertools import pairwise
from math import isfinite

import numpy as np

from .voice import ROLES, VOWELS


@dataclass(frozen=True)
class Tone:
    start_s: float
    end_s: float
    pitch: float
    vowel: str = "a"
    velocity: float = 80
    end_velocity: float | None = None
    legato: bool | None = None
    breath: bool = False
    end_vowel: str | None = None

    def __post_init__(self):
        if not (
            0 <= self.start_s < self.end_s
            and isfinite(self.end_s)
            and 24 <= self.pitch <= 96
            and self.vowel in tuple(VOWELS)
            and 1 <= self.velocity <= 127
            and (self.end_velocity is None or 1 <= self.end_velocity <= 127)
            and (self.end_vowel is None or self.end_vowel in tuple(VOWELS))
            and self.legato in (True, False, None)
        ):
            raise ValueError("Invalid pitch, vowel, timing or velocity")

    @property
    def final(self):
        return self.velocity if self.end_velocity is None else self.end_velocity


@dataclass(frozen=True)
class Line:
    role: str
    tones: tuple[Tone, ...]

    def __post_init__(self):
        object.__setattr__(self, "tones", tuple(self.tones))
        if self.role not in tuple(ROLES) or not all(isinstance(t, Tone) for t in self.tones):
            raise ValueError("Expected S, A, T or B and a sequence of Tone events")
        if any(a.end_s > b.start_s + 1e-8 for a, b in pairwise(self.tones)):
            raise ValueError("A singing line must be ordered and monophonic")

    @classmethod
    def from_notes(cls, role, rows, vowels="a", velocity=76):
        """Read [onset seconds, release seconds, concert MIDI, ...]. Ignore extra columns."""
        if not vowels:
            raise ValueError("Supply at least one vowel")
        tones = []
        for i, (a, b, p, *_) in enumerate(rows):
            v = velocity if np.ndim(velocity) == 0 else velocity[i]
            tones.append(Tone(float(a), float(b), float(p), vowels[i % len(vowels)], float(v)))
        return cls(role, tuple(tones))

    @classmethod
    def from_score(cls, role, score, chair, vowels="a"):
        selected = []
        for w in score.notes:
            attack = score.attacks[w.attack]
            if attack.chair == chair:
                selected.append(
                    (score.time(w.start), score.time(w.stop), attack.pitch, attack.velocity)
                )
        if not selected:
            raise ValueError("No matching chair")
        selected.sort()
        return cls.from_notes(role, selected, vowels, [r[3] for r in selected])

    @classmethod
    def from_midi(cls, role, path, vowels="a", channel=None):
        """Read one monophonic MIDI channel, honoring all tempo events."""
        import mido

        active = {}
        rows = []
        clock = 0.0
        for msg in mido.MidiFile(path):
            clock += msg.time
            if msg.type not in ("note_on", "note_off") or (
                channel is not None and msg.channel != channel
            ):
                continue
            key = (msg.channel, msg.note)
            if msg.type == "note_on" and msg.velocity:
                if key in active:
                    raise ValueError("Retriggered active MIDI note")
                active[key] = (clock, msg.velocity)
            elif key in active:
                start, v = active.pop(key)
                rows.append((start, clock, msg.note, v))
        if active or not rows:
            raise ValueError("No complete MIDI line")
        rows.sort()
        return cls.from_notes(role, rows, vowels, [r[3] for r in rows])


@dataclass(frozen=True)
class Player:
    """Tract displacement in semitones. All scales are multiplicative."""

    detune_cents: float = 0.0
    tract_shift: float = 0.0
    tilt_db_octave: float = 0.0
    vibrato_depth: float = 1.0
    vibrato_rate: float = 1.0
    attack_scale: float = 1.0
    glide_scale: float = 1.0
    breath_level: float = 1.0
    motion_scale: float = 1.0

    def __post_init__(self):
        if not (
            abs(self.detune_cents) <= 100
            and abs(self.tract_shift) <= 3
            and abs(self.tilt_db_octave) <= 4
            and 0 <= self.vibrato_depth <= 1.8
            and 0.6 <= self.vibrato_rate <= 1.5
            and 0.3 <= self.attack_scale <= 3
            and 0.3 <= self.glide_scale <= 2.5
            and 0 <= self.breath_level <= 3
            and 0 <= self.motion_scale <= 2
        ):
            raise ValueError("Player gesture out of range")
