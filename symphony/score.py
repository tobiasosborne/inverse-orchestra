"""A written note points to its acoustic event. Pitch, instrument and identity have one owner."""

import bisect
import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cached_property
from math import isfinite
from typing import ClassVar

import numpy as np

from experiments.provenance import _atomic_file
from orchestra.parts import ORDER, PARTS, PERC

PPQ = 24
LETTERS = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11), strict=True))


def _integer(value):
    return type(value) is int


def ticks(quarters):
    value = float(quarters) * PPQ
    if not isfinite(value) or abs(round(value) - value) > 1.0e-6:
        raise ValueError(f"{quarters} quarters cannot be represented on this grid")
    return round(value)


@dataclass(frozen=True, order=True)
class Chair:
    section: int
    desk: int = 1

    def __post_init__(self):
        if not (
            _integer(self.section)
            and 0 <= self.section < len(PARTS)
            and _integer(self.desk)
            and self.desk > 0
        ):
            raise ValueError("Invalid section or desk")

    @property
    def code(self):
        return f"S{self.section:02d}D{self.desk:02d}"

    @property
    def part(self):
        return PARTS[self.section]

    @property
    def label(self):
        suffix = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")
        return (
            f"{self.part.name} {suffix[self.desk - 1] if self.desk <= len(suffix) else self.desk}"
        )


@dataclass(frozen=True)
class Attack:
    """One proposed sounding attack. Coincident doubles have distinct indices."""

    start: float
    end: float
    pitch: int
    chair: Chair
    velocity: int
    confidence: float
    affinity: float
    source: int = -1

    def __post_init__(self):
        if not (isfinite(self.start) and isfinite(self.end) and 0 <= self.start < self.end):
            raise ValueError("Invalid acoustic interval")
        if (
            not isinstance(self.chair, Chair)
            or not _integer(self.pitch)
            or not 0 <= self.pitch <= 127
        ):
            raise ValueError("Invalid chair or pitch")
        if not _integer(self.velocity) or not 1 <= self.velocity <= 127:
            raise ValueError("Expected MIDI velocity from 1 through 127")
        if not (0 <= self.confidence <= 1 and 0 <= self.affinity <= 1):
            raise ValueError("Invalid attack or part confidence")
        if not _integer(self.source) or self.source < -1:
            raise ValueError("Invalid observation index")

    @property
    def part(self):
        return self.chair.section


@dataclass(frozen=True)
class Bar:
    """Concert key and signature. A pickup or a clipped final bar can be short."""

    start: int
    stop: int
    numerator: int
    denominator: int
    fifths: int = 0
    mode: str = "major"

    def __post_init__(self):
        if not all(
            map(_integer, (self.start, self.stop, self.numerator, self.denominator, self.fifths))
        ):
            raise ValueError("Expected integer ticks, meter and key")
        if self.denominator not in (1, 2, 4, 8, 16, 32) or self.numerator < 1:
            raise ValueError("Invalid time signature")
        if self.start < 0 or self.stop <= self.start or self.stop - self.start > self.full:
            raise ValueError("Invalid measure length")
        if not -7 <= self.fifths <= 7 or self.mode not in ("major", "minor"):
            raise ValueError("Invalid key signature")

    @property
    def full(self):
        return PPQ * 4 * self.numerator // self.denominator

    @property
    def short(self):
        return self.stop - self.start < self.full

    @property
    def meter(self):
        return self.numerator, self.denominator


@dataclass(frozen=True)
class Written:
    """Absolute written ticks, before splitting a note at barlines or into ties."""

    attack: int
    start: int
    stop: int
    voice: int = 1
    detached: bool = False
    # Written concert spelling at the start of this entire tied note.
    spelling: tuple[str, int, int] | None = None

    def __post_init__(self):
        if not all(map(_integer, (self.attack, self.start, self.stop, self.voice))):
            raise ValueError("Non-integer note coordinates")
        if self.spelling is not None:
            if not isinstance(self.spelling, tuple) or len(self.spelling) != 3:
                raise ValueError("Expected (step, alteration, octave) for a spelling")
            step, alter, octave = self.spelling
            if (
                not isinstance(step, str)
                or step not in LETTERS
                or not _integer(alter)
                or abs(alter) > 2
                or not _integer(octave)
                or not 0 <= octave <= 9
            ):
                raise ValueError("Invalid concert spelling")
        if (
            self.attack < 0
            or not 0 <= self.start < self.stop
            or self.voice < 1
            or type(self.detached) is not bool
        ):
            raise ValueError("Invalid written note")


@dataclass(frozen=True)
class Score:
    """An immutable assignment of acoustic attacks to written positions and voices."""

    FORMAT: ClassVar[str] = "inverse-orchestra/symphony-1"
    SPELLED_FORMAT: ClassVar[str] = "inverse-orchestra/symphony-2"
    bars: tuple[Bar, ...]
    clock: tuple[tuple[int, float], ...]
    attacks: tuple[Attack, ...]
    notes: tuple[Written, ...]

    def __post_init__(self):
        if (
            not self.bars
            or self.bars[0].start != 0
            or any(a.stop != b.start for a, b in zip(self.bars, self.bars[1:]))
        ):
            raise ValueError("Missing or noncontiguous measures")
        if any(bar.short for bar in self.bars[1:-1]):
            raise ValueError("A short measure must be at an excerpt boundary")
        if len(self.clock) < 2 or self.clock[0][0] != 0 or self.clock[-1][0] != self.bars[-1].stop:
            raise ValueError("Performance clock must span the edition")
        for i, (tick, t) in enumerate(self.clock):
            if (
                not _integer(tick)
                or not isfinite(t)
                or (i and (tick <= self.clock[i - 1][0] or t <= self.clock[i - 1][1]))
            ):
                raise ValueError("Nonmonotonic performance clock")
        seen = set()
        busy = {}
        ends = {}
        for n in sorted(self.notes, key=lambda x: x.start):
            if n.attack in seen or n.attack >= len(self.attacks) or n.stop > self.bars[-1].stop:
                raise ValueError("Duplicate attack or note outside score")
            seen.add(n.attack)
            a = self.attacks[n.attack]
            if n.spelling is not None:
                letter, alter, octave = n.spelling
                if a.part == PERC or 12 * (octave + 1) + LETTERS[letter] + alter != a.pitch:
                    raise ValueError("Spelling does not represent the sounding pitch")
            line = a.chair, n.voice
            if line in busy and busy[line][1] > n.start and busy[line] != (n.start, n.stop):
                raise ValueError("Overlapping spans in one voice")
            busy[line] = n.start, n.stop
            key = a.chair, a.pitch
            if ends.get(key, -1) > n.start:
                raise ValueError("Ambiguous unison within one desk")
            ends[key] = n.stop

    @property
    def chairs(self):
        active = {self.attacks[n.attack].chair for n in self.notes}
        return tuple(sorted(active, key=lambda c: (ORDER.index(c.section), c.desk)))

    def locate(self, tick):
        if not 0 <= tick < self.bars[-1].stop:
            raise ValueError("Position outside the score")
        bar = bisect.bisect_right(self.bars, tick, key=lambda b: b.start) - 1
        return bar, tick - self.bars[bar].start

    @cached_property
    def _knots(self):
        points = np.array(self.clock, dtype=float).T.copy()
        points.setflags(write=False)
        return points

    def time(self, tick):
        q = np.asarray(tick)
        if not np.all((q >= 0) & (q <= self.bars[-1].stop)):
            raise ValueError("Clock query outside the score")
        return np.interp(q, *self._knots)

    def alignment(self, tolerance=0.10):
        """Measure attack drift independently from held length and score order."""
        if not isfinite(tolerance) or tolerance < 0:
            raise ValueError("Expected finite nonnegative tolerance")
        heard = np.array([a.start for _, a in self.rows()])
        written = self.time([n.start for n in self.notes])
        error = abs(heard - written)
        return {
            "attacks": len(heard),
            "tolerance_seconds": tolerance,
            "outside": [self.notes[i].attack for i in np.flatnonzero(error > tolerance + 1e-8)],
            "maximum_seconds": float(error.max(initial=0)),
            "median_seconds": float(np.median(error)) if len(error) else None,
        }

    def validate_evidence(self, tolerance):
        """Require acoustic correspondence for an inferred draft before publication.

        A score edited later can deliberately move a note. Keep the original
        attack available for auditing instead of silently shifting its time.
        """
        report = self.alignment(tolerance)
        if report["outside"]:
            raise ValueError(f"Attack evidence too far from the grid: {report['outside'][:5]}")
        return report

    def rows(self):
        for note in self.notes:
            yield note, self.attacks[note.attack]

    def ledger(self):
        """Keep desk identities and multiplicities through independent export checks."""
        return Counter((a.chair.code, n.voice, n.start, n.stop, a.pitch) for n, a in self.rows())

    def with_spellings(self, spellings):
        """Apply concert names in note order without changing events or durations."""
        names = tuple(spellings)
        if len(names) != len(self.notes):
            raise ValueError("Expected one spelling for every written event")
        notes = tuple(replace(n, spelling=name) for n, name in zip(self.notes, names, strict=True))
        return replace(self, notes=notes)

    def payload(self):
        """Return one canonical record, preserving historical unspelled bytes."""
        data = asdict(self)
        named = any(n.spelling is not None for n in self.notes)
        if not named:
            for n in data["notes"]:
                del n["spelling"]
        version = self.SPELLED_FORMAT if named else self.FORMAT
        return {"format": version, "ticks_per_quarter": PPQ, **data}

    def save(self, path):
        payload = self.payload()
        raw = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
        with _atomic_file(path) as f:
            f.write(raw.encode("utf-8"))

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text())
        version = data.get("format")
        if version not in (cls.FORMAT, cls.SPELLED_FORMAT) or data.get("ticks_per_quarter") != PPQ:
            raise ValueError("Unsupported score encoding")
        if version == cls.SPELLED_FORMAT:
            if not all("spelling" in n for n in data["notes"]) or not any(
                n["spelling"] is not None for n in data["notes"]
            ):
                raise ValueError("Incomplete spelling ledger")
            for n in data["notes"]:
                if n["spelling"] is not None:
                    if not isinstance(n["spelling"], list):
                        raise ValueError("Expected a written spelling triple")
                    n["spelling"] = tuple(n["spelling"])
        elif any("spelling" in n for n in data["notes"]):
            raise ValueError("Unexpected spelling in legacy format")
        return cls(
            tuple(Bar(**b) for b in data["bars"]),
            tuple(map(tuple, data["clock"])),
            tuple(Attack(**{**a, "chair": Chair(**a["chair"])}) for a in data["attacks"]),
            tuple(Written(**n) for n in data["notes"]),
        )
