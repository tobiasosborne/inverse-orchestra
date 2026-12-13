"""Grade MusicNet absolute elapsed positions and acoustic attacks without alignment."""

import csv
import json
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

import numpy as np

from orchestra.parts import PARTS
from symphony.score import PPQ, Attack, Chair, Score

from .beethoven_grade import WrittenScore, read_musicxml, tally
from .chamber_metrics import _time_matches, summarize_panel

SAMPLE_RATE = 44100
DECIMAL_TOLERANCE = Fraction(1, 200)
GM_PROGRAM = {p.gm + 1: i for i, p in enumerate(PARTS[:5])}
# The separate MusicNet nominal note-value field has its own vocabulary.
NAMED_DURATIONS = {
    "whole": Fraction(4),
    "half": Fraction(2),
    "quarter": Fraction(1),
    "eighth": Fraction(1, 2),
    "sixteenth": Fraction(1, 4),
    "thirty second": Fraction(1, 8),
    "triplet": Fraction(1, 3),
    "triplet sixteenth": Fraction(1, 6),
    "triplet thirty second": Fraction(1, 12),
    "triplet sixty fourth": Fraction(1, 24),
    "dotted half": Fraction(3),
    "dotted quarter": Fraction(3, 2),
    "dotted eighth": Fraction(3, 4),
    "dotted sixteenth": Fraction(3, 8),
    "tied quarter-sixteenth": Fraction(5, 4),
    "tied quarter-thirty second": Fraction(9, 8),
}
REQUIRED_COLUMNS = {
    "start_time",
    "end_time",
    "instrument",
    "note",
    "start_beat",
    "end_beat",
    "note_value",
}


@dataclass(frozen=True)
class Annotation:
    pitch: int
    section: int | None
    program: int | None
    start_sample: int | None
    end_sample: int | None
    quarter: Fraction | None
    duration: Fraction | None
    named_duration: Fraction | None
    rate: int

    @property
    def start(self):
        return self.start_sample / self.rate if self.start_sample is not None else None


@dataclass(frozen=True)
class LiveReference:
    notes: tuple[Annotation, ...]
    attacks: tuple[Annotation, ...]
    diagnostics: dict


def _decimal(s):
    try:
        return Fraction(s.strip())
    except (ValueError, ZeroDivisionError):
        return None


def _number(s):
    try:
        return int(s)
    except ValueError:
        return None


def grid_coordinate(value):
    """Canonicalize decimal serialization near a single representable quarter position."""
    if value is None or value < 0:
        return None
    close = Fraction(round(value * PPQ), PPQ)
    return close if abs(value - close) <= DECIMAL_TOLERANCE else None


def _span(value):
    if value is None or value <= 0:
        return None
    normalized = grid_coordinate(value)
    return normalized if normalized and normalized > 0 else None


def read_reference(path, *, frames=None, sample_rate=SAMPLE_RATE):
    """Preserve all CSV attack rows in the symbolic denominator.

    Invalid or out-of-range sample onsets are excluded only from elapsed
    seconds metrics. Invalid beat coordinates and durations remain misses.
    """
    if sample_rate != SAMPLE_RATE or (frames is not None and frames <= 0):
        raise ValueError("MusicNet sample coordinates require the original 44.1 kHz file")
    notes = []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        fields = rows.fieldnames or []
        if not REQUIRED_COLUMNS <= set(fields) or len(set(fields)) != len(fields):
            raise ValueError("Unrecognized MusicNet alignment CSV fields")
        for i, row in enumerate(rows, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Incomplete MusicNet annotation at row {i}")
            pitch = _number(row["note"])
            if pitch is None or not 0 <= pitch <= 127:
                raise ValueError(f"Invalid MIDI pitch in MusicNet annotation at row {i}")
            program = _number(row["instrument"])
            notes.append(
                Annotation(
                    pitch,
                    GM_PROGRAM.get(program),
                    program,
                    _number(row["start_time"]),
                    _number(row["end_time"]),
                    _decimal(row["start_beat"]),
                    _decimal(row["end_beat"]),
                    NAMED_DURATIONS.get(row["note_value"].strip().casefold()),
                    sample_rate,
                )
            )
    if not notes:
        raise ValueError("Empty MusicNet alignment")
    attacks = tuple(
        n
        for n in notes
        if n.start_sample is not None
        and n.start_sample >= 0
        and (frames is None or n.start_sample < frames)
    )
    onset_pairs = Counter((n.section, n.pitch, n.quarter) for n in notes if n.quarter is not None)
    diagnostics = {
        "reference_attacks": len(notes),
        "covered_acoustic_attacks": len(attacks),
        "sample_onsets_outside_recording_or_missing": len(notes) - len(attacks),
        "unknown_or_nonpositive_audio_releases": sum(
            n.end_sample is None or n.end_sample <= n.start_sample for n in attacks
        ),
        "unmapped_programs": dict(Counter(str(n.program) for n in notes if n.section is None)),
        "acoustic_onsets_monotonic": all(
            a.start_sample <= b.start_sample for a, b in pairwise(attacks)
        ),
        "missing_quarter_onsets": sum(n.quarter is None for n in notes),
        "onsets_off_export_grid": sum(grid_coordinate(n.quarter) is None for n in notes),
        "spans_off_export_grid": sum(
            grid_coordinate(n.quarter) is None or _span(n.duration) is None for n in notes
        ),
        "missing_or_nonpositive_raw_durations": sum(
            n.duration is None or n.duration <= 0 for n in notes
        ),
        "unknown_named_durations": sum(n.named_duration is None for n in notes),
        "duplicate_symbolic_attacks_on_same_section_pitch_and_quarter": sum(
            v - 1 for v in onset_pairs.values()
        ),
        "sample_rate": sample_rate,
        "elapsed_grid_ppq": PPQ,
        "csv_tolerance_quarters": str(DECIMAL_TOLERANCE),
        "printed_bars_available_from_csv": False,
    }
    return LiveReference(tuple(notes), attacks, diagnostics)


def read_attacks(path):
    """Read the immutable event ledger shared by original and ranked clocks."""
    raw = json.loads(Path(path).read_bytes())
    events = raw["attacks"] if isinstance(raw, dict) else raw
    if not isinstance(events, list):
        raise TypeError("Expected a list of serialized symphony Attack records")
    return tuple(Attack(**(item | {"chair": Chair(**item["chair"])})) for item in events)


def grade_attacks(prediction, reference, *, section=True):
    result = {}
    if isinstance(prediction, Score):
        prediction = prediction.attacks
    attacks = tuple(prediction) if prediction is not None else ()
    for ms in (50, 100):
        result[f"pitch{ms}"] = _time_matches(
            attacks, reference.attacks, ms / 1000, lambda n: n.pitch
        )
        if section:
            # Annotated notes store the section separately from the program.
            result[f"section{ms}"] = _time_matches(
                attacks,
                reference.attacks,
                ms / 1000,
                lambda n: (n.pitch, n.section if isinstance(n, Annotation) else n.chair.section),
            )
    return result


def _counts(predicted, actual):
    p, r = Counter(predicted), Counter(actual)
    return tally((p & r).total(), p.total(), r.total())


def _key(n, position, use_section):
    return (n.pitch, n.section, position) if use_section else (n.pitch, position)


def grade_written(prediction: WrittenScore | None, reference, *, section=True):
    """Grade joined notes from the exported score on exact elapsed score time."""
    predicted = prediction.notes if prediction is not None else ()
    output = {}
    scopes = (False, True) if section else (False,)
    for by_section in scopes:
        name = "section" if by_section else "pitch"
        printed = [(_key(n, n.elapsed, by_section), n.duration) for n in predicted]
        label = [
            (_key(n, grid_coordinate(n.quarter), by_section), _span(n.duration), n.named_duration)
            for n in reference.notes
        ]
        output[f"elapsed_{name}_onset"] = _counts(
            (key for key, _ in printed), (key for key, _, _ in label)
        )
        output[f"elapsed_{name}_span"] = _counts(printed, ((key, raw) for key, raw, _ in label))
        output[f"elapsed_{name}_named_span"] = _counts(
            printed, ((key, named) for key, _, named in label)
        )
    output["coverage"] = reference.diagnostics
    output["xml_diagnostics"] = prediction.diagnostics if prediction is not None else {}
    return output


def grade_musicxml(path, reference, *, part_map=None, section=True):
    if path is None:
        return grade_written(None, reference, section=section)
    predicted = read_musicxml(path, part_map, concert_pitch=True)
    if not section and len(predicted.parts) > 1:
        raise ValueError("The ungrouped arm must use one anonymous part")
    return grade_written(predicted, reference, section=section)


def grade_clock(clock, reference):
    """Compare a fixed time map to aligned sample/time and score-quarter pairs."""
    valid = [n for n in reference.attacks if n.quarter is not None and n.quarter >= 0]
    result = {"clock_anchor_coverage": len(valid)}
    if clock is None or not valid:
        count, err = 0, np.empty(0)
    else:
        count = len(valid)
        positions = clock.position([n.start for n in valid])
        err = abs(positions - np.array([float(n.quarter) for n in valid]))
    for size, name in ((0.125, "eighth"), (0.50, "half")):
        result[f"clock_within_{name}_quarter"] = tally(int((err <= size).sum()), count, len(valid))
    return result


def summarize(readings, rows):
    """Use equal work weights and paired 20,000-draw work bootstrap per roster mode."""
    return {
        mode: summarize_panel(arms["ranked"], rows, control=arms["original"])
        | {
            "original": summarize_panel(arms["original"], rows),
        }
        for mode, arms in readings.items()
    }
