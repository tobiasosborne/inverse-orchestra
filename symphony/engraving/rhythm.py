"""Split exact written spans into readable bar tokens without changing their times."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import groupby

from symphony.score import PPQ, Attack, Written

WHOLE = 4 * PPQ
TYPES = (
    (1, "whole", "1"),
    (2, "half", "2"),
    (4, "quarter", "4"),
    (8, "eighth", "8"),
    (16, "16th", "16"),
    (32, "32nd", "32"),
    (64, "64th", "64"),
)


@dataclass(frozen=True)
class Value:
    ticks: int
    xml: str
    lily: str
    dots: int


def _values(triplet):
    values = []
    for denominator, xml, lily in TYPES:
        for dots, multiplier in enumerate((Fraction(1), Fraction(3, 2), Fraction(7, 4))):
            duration = Fraction(WHOLE, denominator) * multiplier
            actual = duration * Fraction(2, 3) if triplet else duration
            if actual.denominator == 1:
                values.append(Value(int(actual), xml, lily, dots))
    return tuple(sorted(values, key=lambda x: -x.ticks))


VALUES = {False: _values(False), True: _values(True)}


@dataclass(frozen=True)
class Tone:
    note: Written
    attack: Attack


@dataclass(frozen=True)
class Chord:
    start: int
    stop: int
    tones: tuple[Tone, ...]


@dataclass(frozen=True)
class Token:
    start: int
    stop: int
    value: Value
    chord: Chord | None
    triplet: bool
    bracket_start: bool = False
    bracket_stop: bool = False


class Layout:
    """Sparse chair/measure/voice index. Chord objects are shared over barlines."""

    def __init__(self, score):
        self.score = score
        self.chairs = score.chairs or (None,)
        rows = defaultdict(list)
        for note, attack in score.rows():
            rows[attack.chair, note.voice].append(Tone(note, attack))
        starts = [bar.start for bar in score.bars]
        self.active = defaultdict(dict)
        self.occupied = defaultdict(set)
        for (chair, voice), tones in rows.items():
            tones.sort(key=lambda t: (t.note.start, t.note.stop, t.attack.pitch))
            for (start, stop), members in groupby(tones, key=lambda t: (t.note.start, t.note.stop)):
                chord = Chord(start, stop, tuple(members))
                lo = bisect_right(starts, start) - 1
                hi = bisect_right(starts, stop - 1)
                for i in range(lo, hi):
                    self.active[chair, i].setdefault(voice, []).append(chord)
                    self.occupied[chair].add(i)

    def voices(self, chair, index):
        return self.active.get((chair, index), {})

    def number(self, index):
        return index + 1 - self.score.bars[0].short


def _spans(chords, start, stop):
    """Partition a voice's measure into chords and intervening rests."""
    cursor = start
    for chord in chords:
        first = max(chord.start, start)
        last = min(chord.stop, stop)
        if cursor < first:
            yield cursor, first, None
        yield first, last, chord
        cursor = last
    if cursor < stop:
        yield cursor, stop, None


@lru_cache(maxsize=1024)
def _triplet_candidates(width, cuts):
    """Choose local 3:2 groups whose notation can express every event boundary."""
    if all(t % 3 == 0 for t in cuts):
        return 0, ()
    lo, hi = cuts[0], cuts[-1]
    cell = width // 3
    subdivisions = 0
    while any(t % cell for t in cuts):
        cell //= 2
        subdivisions += 1
    direct = (1 + 2 * subdivisions + (lo != 0 or hi != width), ((lo, hi),))
    if width == 3:
        return direct
    pivot = width // 2
    if lo < pivot:
        left = _triplet_candidates(pivot, tuple(t for t in cuts if t < pivot) + (min(hi, pivot),))
    else:
        left = 0, ()
    if hi > pivot:
        right = _triplet_candidates(
            pivot, (max(0, lo - pivot),) + tuple(t - pivot for t in cuts if t > max(lo, pivot))
        )
    else:
        right = 0, ()
    split = left[0] + right[0], left[1] + tuple((a + pivot, b + pivot) for a, b in right[1])
    return direct if (direct[0], subdivisions) <= (split[0], 0) else split


def _triplets(spans, start, stop, origin, width):
    boundaries = [span[0] for span in spans] + [stop]
    if all((t - origin) % 3 == 0 for t in boundaries):
        return ()
    groups = []
    left = start - (start - origin) % width
    j = 0
    while left < stop:
        right = left + width
        lo = max(left, start)
        hi = min(right, stop)
        while j < len(boundaries) and boundaries[j] <= lo:
            j += 1
        cuts = [lo - left]
        while j < len(boundaries) and boundaries[j] < hi:
            cuts.append(boundaries[j] - left)
            j += 1
        cuts.append(hi - left)
        groups.extend((a + left, b + left) for a, b in _triplet_candidates(width, tuple(cuts))[1])
        left = right
    return groups


def pulse_ticks(bar):
    unit = WHOLE // bar.denominator
    return 3 * unit if bar.numerator >= 6 and bar.numerator % 3 == 0 else unit


def _metrical(start, stop, pulse, numerator, value, is_rest):
    """Expose strong syncopations while retaining conventional longer note values."""
    if start % pulse and start // pulse != (stop - 1) // pulse:
        return False
    if value.ticks < pulse and (value.dots or is_rest):
        # A dotted sixteenth/eighth requires the alignment of the corresponding
        # undotted value, even when contained inside a beat.
        undotted = WHOLE // int(value.lily)
        if start % undotted:
            return False
    if numerator == 4:
        halfway = 2 * pulse
        if 0 < start < halfway < stop:
            return False
    return True


@lru_cache(maxsize=16384)
def _spell_span(start, stop, pulse, numerator, triplet, is_rest):
    """Find a shortest readable spelling over a few beats or a triplet cell."""
    stride = 1 if triplet else 3
    solutions = {stop: (0, 0, None)}
    for at in range(stop - stride, start - 1, -stride):
        best = None
        for value in VALUES[triplet]:
            end = at + value.ticks
            if end not in solutions or (
                not triplet and not _metrical(at, end, pulse, numerator, value, is_rest)
            ):
                continue
            count, dots, _ = solutions[end]
            cost = count + 1, dots + value.dots
            if best is None or cost < best[:2]:
                best = (*cost, value)
        if best is not None:
            solutions[at] = best
    values = []
    while start < stop:
        if start not in solutions:
            raise ValueError(f"No note value for metrical ticks {start}–{stop}")
        value = solutions[start][2]
        values.append(value)
        start += value.ticks
    return tuple(values)


def bar_tokens(chords, bar, *, pickup=False):
    """Yield a complete voice for a measure, with exact ordinary and triplet durations."""
    start, stop = bar.start, bar.stop
    origin = stop - bar.full if pickup else start
    spans = tuple(_spans(chords, start, stop))
    triplets = _triplets(spans, start, stop, origin, min(PPQ, WHOLE // bar.denominator))
    regions = []
    cursor = start
    for a, b in triplets:
        if cursor < a:
            regions.append((cursor, a, False))
        regions.append((a, b, True))
        cursor = b
    if cursor < stop:
        regions.append((cursor, stop, False))

    j = 0
    for a, b, triplet in regions:
        cursor = a
        while cursor < b:
            while spans[j][1] <= cursor:
                j += 1
            finish = min(b, spans[j][1])
            chord = spans[j][2]
            values = _spell_span(
                cursor - origin,
                finish - origin,
                pulse_ticks(bar),
                bar.numerator,
                triplet,
                chord is None,
            )
            for value in values:
                end = cursor + value.ticks
                yield Token(
                    cursor,
                    end,
                    value,
                    chord,
                    triplet,
                    triplet and cursor == a,
                    triplet and end == b,
                )
                cursor = end


def rest_runs(layout, chair, marked=()):
    """Return compressible empty measure runs, split by visible navigation changes."""
    bars = layout.score.bars
    occupied = layout.occupied.get(chair, ())
    marked = set(marked)
    runs = {}
    start = end = 0
    while start < len(bars):
        if bars[start].short or start in occupied:
            start += 1
            continue
        end = start + 1
        while (
            end < len(bars)
            and not bars[end].short
            and end not in occupied
            and end not in marked
            and (bars[end].meter, bars[end].fifths, bars[end].mode)
            == (bars[start].meter, bars[start].fifths, bars[start].mode)
        ):
            end += 1
        if end - start >= 2:
            runs[start] = end - start
        start = end
    return runs
