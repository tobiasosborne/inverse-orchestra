"""Shared rhythmic spelling, transposition and system planning for PDF and MusicXML."""

from dataclasses import dataclass
from functools import lru_cache

from orchestra.chorale_parts import CATALOG
from orchestra.engrave import LETTERS, NATURAL, spell
from orchestra.engrave import TONICS as COMMON_KEYS
from orchestra.notation import DURATIONS, Token
from orchestra.pulse import Q

TONICS = {
    **COMMON_KEYS,
    "dorian": ["aes", "ees", "bes", "f", "c", "g", "d", "a", "e", "b", "fis", "cis", "gis"],
}


@dataclass(frozen=True)
class Work:
    title: str
    melody: str = ""
    number: str = ""
    source: str = ""


@dataclass(frozen=True)
class Transposition:
    label: str = ""
    steps: int = 0
    semitones: int = 0
    octaves: int = 0

    @property
    def shift(self):
        return self.semitones + 12 * self.octaves

    def key(self, fifths):
        k = fifths + 7 * self.semitones - 12 * self.steps
        if k > 6:
            k -= 12
        if k < -6:
            k += 12
        return k


# Written pitch rises by this interval. MusicXML describes the inverse.
BB = Transposition("in B♭", 1, 2)
F = Transposition("in F", 4, 7)
TRANSPOSE = {
    "Clarinet": BB,
    "Trumpet": BB,
    "Flugelhorn": BB,
    "Horn": F,
    "English horn": F,
    "Bass clarinet": Transposition("in B♭", 1, 2, 1),
    "Alto saxophone": Transposition("in E♭", 5, 9),
    "Baritone saxophone": Transposition("in E♭", 5, 9, 1),
    "Piccolo": Transposition("", 0, 0, -1),
    "Double bass": Transposition("", 0, 0, 1),
}
CONCERT = Transposition()


def transposition(k, written):
    return TRANSPOSE.get(CATALOG[k].name, CONCERT) if written else CONCERT


def full_name(k, written):
    return (CATALOG[k].name + " " + transposition(k, written).label).strip()


def clef(k, written):
    if written and CATALOG[k].name in {"Bass clarinet", "Baritone saxophone", "Piccolo"}:
        return "treble"
    if CATALOG[k].name == "Double bass":
        return "bass"
    return CATALOG[k].clef.split("^")[0].split("_")[0]


def segments(start, stop, a, b, meter, is_rest):
    """Use whole beats when possible, respecting compound beats and strong divisions."""
    beats, unit = meter
    if unit not in (2, 4, 8):
        raise ValueError(f"Unsupported beat type {unit}")
    beat = 4 * Q // unit
    group = beat * 3 if beats > 3 and beats % 3 == 0 else beat
    length = b - a
    origin = b - beats * beat if length < beats * beat and a == 0 else a
    t = start
    fine = bool(t % 3 or stop % 3)
    durations = DURATIONS + [(4.5, 16, True), (1.5, 32, False)] if fine else DURATIONS
    while t < stop:
        for duration, denom, dot in durations:
            if fine and duration == 3 and stop - t == 4.5:
                continue
            if duration > stop - t:
                continue
            if (t - origin) % beat and (t - origin) // beat != (t - origin + duration - 1) // beat:
                continue
            if (
                group > beat
                and duration < length
                and (t - origin) // group != (t - origin + duration - 1) // group
            ):
                continue
            if beats == 4 and duration > beat and 0 < t - origin < 2 * beat < t - origin + duration:
                continue
            if is_rest and dot and duration != length and duration != group:
                continue
            if duration == 9 and (t - origin) % Q:
                continue
            if duration == 6 and (t - origin) % 6:
                continue
            yield t, duration, denom, dot
            t += duration
            break
        else:
            raise ValueError(f"Cannot spell {t} to {stop} in {meter}")


def bar_tokens(chords, a, b, meter):
    t = a
    for ch in chords:
        if ch.b <= a or ch.a >= b:
            continue
        if max(ch.a, a) < t or ch.b <= ch.a or len(ch.notes) != 1:
            raise ValueError("Inconsistent monophonic line")
        if ch.a > t:
            for tok in segments(t, ch.a, a, b, meter, True):
                yield Token(*tok, None, False)
        for tok in segments(max(a, ch.a), min(b, ch.b), a, b, meter, False):
            yield Token(*tok, ch, False)
        t = min(ch.b, b)
    for tok in segments(t, b, a, b, meter, True):
        yield Token(*tok, None, False)


def beam_groups(tokens, meter, bar_start):
    beats, unit = meter
    group = 3 * 4 * Q // unit if beats > 3 and beats % 3 == 0 else Q
    marks = {}
    i = 0
    while i < len(tokens):
        t = tokens[i]
        j = i
        while j < len(tokens):
            q = tokens[j]
            if (
                not q.chord
                or q.denom < 8
                or (q.start - bar_start) // group != (t.start - bar_start) // group
            ):
                break
            j += 1
        if j > i + 1:
            for x in range(i, j):
                marks[x] = "begin" if x == i else "end" if x == j - 1 else "continue"
        i = max(i + 1, j)
    return marks


class Edition:
    def __init__(self, score, info, work):
        self.score, self.info, self.work = score, info, work
        self.bars = list(map(int, score.grid.bars))
        self.meters = [tuple(m) for m in info["meters"]]
        self.pickup = info["pickup_ticks"]
        self.fermatas = set(info["fermatas"])
        self.tempo = round(60 / info["pulse_seconds"])
        self.size = len(self.meters)
        if len(self.bars) != self.size + 1 or self.bars[0] != 0:
            raise ValueError("Missing or inconsistent measures")
        self.notes = {}
        self.weights = []
        for i, (a, b) in enumerate(zip(self.bars, self.bars[1:])):
            meter = self.meters[i]
            full = meter[0] * Q * 4 // meter[1]
            if b <= a or (
                b - a != full
                and not (i == 0 and b - a == self.pickup or i == self.size - 1 and b - a < full)
            ):
                raise ValueError(f"Bar {i + 1} {b - a} ticks incompatible with {meter}")
            attacks = set()
            for k, chords in score.parts.items():
                line = list(bar_tokens(chords, a, b, meter))
                assert sum(n.duration for n in line) == b - a
                self.notes[k, i] = line
                attacks.update(n.start for n in line)
            self.weights.append(
                len(attacks) + 0.5 + 0.4 * (b - a) / Q + int(i > 0 and meter != self.meters[i - 1])
            )
        self.parts = list(score.parts)
        self.breaks = self.plan(False)
        self.part_breaks = self.plan(True)

    def plan(self, solo):
        """Balance system widths while preferring ends of phrases."""
        weights = self.weights
        n = self.size
        target = 19 if solo else 30
        systems = min(n, max(1, round(sum(weights) / target)))
        if solo and n >= 10:
            systems = min(6, max(4, systems))
        if not solo and 10 <= n <= 18:
            systems = min(4, max(3, systems))
        ideal = sum(weights) / systems
        sections = {
            tick
            for edit in self.info.get("interpretation", {}).get("edits", [])
            for tick in edit.get("section_ticks", [])
        }

        @lru_cache(None)
        def divide(i, remaining):
            if remaining == 1:
                return ((sum(weights[i:]) / ideal - 1) ** 2, ())
            options = []
            for j in range(i + 1, n - remaining + 2):
                size = sum(weights[i:j])
                cost = (size / ideal - 1) ** 2
                cut = self.bars[j]
                if any(c.a < cut < c.b for _, c, _ in self.score.rows()):
                    cost += 0.14
                if any(self.bars[j - 1] <= t < cut for t in self.fermatas):
                    cost -= 0.04
                if cut in sections:
                    cost -= 0.18
                if j == 1 and self.pickup:
                    cost += 2
                more, breaks = divide(j, remaining - 1)
                options.append((cost + more, (j, *breaks)))
            return min(options)

        return divide(0, systems)[1]

    def pitch(self, ch, tr):
        harmony = {n.pitch % 12 for _, c, n in self.score.rows() if c.a <= ch.a < c.b}
        return spelling(ch.notes[0].pitch, self.score.key, self.score.mode, tr, harmony)

    def gestures(self, k, tok):
        if not tok.chord:
            return None, None, False
        hairpin = self.info.get("hairpins", {}).get(str(k), {}).get(str(tok.start))
        staccato = tok.start in self.info.get("articulation", {}).get(str(k), [])
        slur = None
        for begin, end in self.info.get("slurs", {}).get(str(k), []):
            if begin == tok.start:
                slur = "start"
            if end == tok.start:
                slur = "stop"
        return hairpin, slur, staccato

    def graces(self, k, tok):
        if not tok.chord or tok.tie_in:
            return []
        return [
            g for g in self.info.get("graces", []) if g["staff"] == k and g["tick"] == tok.start
        ]

    def fermata(self, tok):
        return bool(tok.chord and tok.chord.a in self.fermatas and not tok.tie_out)


def spelling(p, key, mode, tr, harmony=None):
    # Preserve diatonic function, including accidentals such as a raised
    # seventh in minor, even when a natural sounds at the same frequency.
    letter, acc, octave = spell(p, key)
    if mode in ("minor", "dorian"):
        tonic = (7 * key + (9 if mode == "minor" else 2)) % 12
        scale = LETTERS.index(TONICS[mode][key + 6][0])
        for semitones, degree in [(11, 6), (9, 5), (4, 2)]:
            if (p - tonic) % 12 == semitones:
                n = (scale + degree) % 7
                alt = (p - NATURAL[n] + 6) % 12 - 6
                if abs(alt) <= 1:
                    letter, acc, octave = LETTERS[n], alt, (p - alt) // 12 - 1
    # Spell an actual triad in stacked thirds. For example, the middle
    # note of a G minor chord must be B flat, even in a zero-sharp key.
    if harmony and len(harmony) == 3:
        for root in sorted(harmony):
            third = (p - root) % 12
            if third in (3, 4) and (root + 7) % 12 in harmony:
                n = (LETTERS.index(spell(root + 60, key)[0]) + 2) % 7
                alt = (p - NATURAL[n] + 6) % 12 - 6
                if abs(alt) <= 1:
                    letter, acc, octave = LETTERS[n], alt, (p - alt) // 12 - 1
    if tr == CONCERT:
        return letter, acc, octave
    if tr.key(key) != key + 7 * tr.semitones - 12 * tr.steps:
        return spell(p + tr.shift, tr.key(key))
    carry, n = divmod(LETTERS.index(letter) + tr.steps, 7)
    octave += carry + tr.octaves
    alt = p + tr.shift - 12 * (octave + 1) - NATURAL[n]
    return LETTERS[n], alt, octave
