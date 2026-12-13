"""Audit independent score files against MusicNet symbolic labels after sealing."""

import bisect
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import mido
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .beethoven_grade import Measure, WrittenScore, read_musicxml, tally
from .chamber_reference import _bar_grid
from .live_grader import DECIMAL_TOLERANCE, GM_PROGRAM, _counts


@dataclass(frozen=True)
class MidiNote:
    pitch: int
    section: int | None
    track: int
    channel: int
    quarter: Fraction
    stop: Fraction | None
    ambiguous_release: bool

    @property
    def written_length(self):
        if self.stop is None or self.ambiguous_release or self.stop <= self.quarter:
            return None
        return self.stop - self.quarter


@dataclass(frozen=True)
class MidiScore:
    notes: tuple[MidiNote, ...]
    measures: tuple[Measure, ...]
    signatures: tuple[tuple[Fraction, tuple[int, int]], ...]
    diagnostics: dict


def _midi_track(track, index, tpq, explicit):
    programs, active, releases = {}, defaultdict(deque), []
    signatures, ambiguous, serial = [], set(), 0
    diagnostics = Counter()
    tick = 0
    for event in track:
        tick += event.time
        if event.type == "time_signature":
            signatures.append((Fraction(tick, tpq), (event.numerator, event.denominator)))
        if event.type == "program_change":
            programs[event.channel] = event.program + 1
        if event.type not in ("note_on", "note_off"):
            continue
        channel = event.channel
        key = channel, event.note
        queue = active[key]
        if event.type == "note_on" and event.velocity:
            if queue:
                ambiguous.update(row[2] for row in queue)
                ambiguous.add(serial)
                diagnostics["overlapping_same_pitch_starts"] += 1
            section = explicit.get(
                (index, channel), explicit.get(index, GM_PROGRAM.get(programs.get(channel)))
            )
            queue.append((tick, section, serial))
            serial += 1
        elif queue:
            start, section, order = queue.popleft()
            releases.append((start, tick, event.note, section, channel, order))
            diagnostics["nonpositive_releases"] += int(tick <= start)
        else:
            diagnostics["orphan_note_offs"] += 1
    for (channel, pitch), queue in active.items():
        for start, section, order in queue:
            releases.append((start, None, pitch, section, channel, order))
            diagnostics["missing_releases"] += 1
    notes = [
        MidiNote(
            p,
            s,
            index,
            c,
            Fraction(a, tpq),
            Fraction(b, tpq) if b is not None else None,
            order in ambiguous,
        )
        for a, b, p, s, c, order in sorted(releases, key=lambda x: (x[0], x[-1]))
    ]
    return notes, signatures, diagnostics


def read_midi(path, *, track_map=None):
    """Use raw PPQ ticks and explicit source metadata, without tempo or pitch correction.

    ``track_map`` can specify section indices by zero-based track or
    (track, channel) pair when programme metadata is insufficient.
    """
    score = mido.MidiFile(Path(path))
    if score.type not in (0, 1) or score.ticks_per_beat <= 0:
        raise ValueError("Expected score MIDI with synchronous positive ticks per quarter")
    tpq = score.ticks_per_beat
    notes, events = [], defaultdict(set)
    diagnostics = Counter()
    for i, track in enumerate(score.tracks):
        observed, signatures, issues = _midi_track(track, i, tpq, track_map or {})
        notes.extend(observed)
        diagnostics.update(issues)
        for at, signature in signatures:
            events[at].add(signature)
    conflicts = [
        q for q, meters in events.items() if len(meters) != 1 or any(min(m) <= 0 for m in meters)
    ]
    signatures = []
    if not conflicts:
        for at, choices in sorted(events.items()):
            sig = next(iter(choices))
            if not signatures or signatures[-1][1] != sig:
                signatures.append((at, sig))
    extent = max(
        (max(n.stop or n.quarter, n.quarter + Fraction(1, tpq)) for n in notes), default=Fraction(0)
    )
    bars, corroborated, uncertainty = _bar_grid(signatures, extent)
    report = (
        dict(diagnostics)
        | uncertainty
        | {
            "ppq": tpq,
            "tracks": len(score.tracks),
            "pitched_attacks": len(notes),
            "attacks_without_known_section": sum(n.section is None for n in notes),
            "releases_with_unambiguous_duration": sum(n.written_length is not None for n in notes),
            "nominal_measures": len(bars),
            "corroborated_phase_measures": len(corroborated),
            "explicit_meter_event_count": len(signatures),
            "conflicting_meter_event_count": len(conflicts),
            "literal_printed_bars_available_from_midi": False,
        }
    )
    return MidiScore(tuple(notes), bars, tuple(signatures), report)


def _diagnostic_matrices(labels, score):
    valid = [n for n in labels if n.quarter is not None]
    aq = np.array([float(n.quarter) for n in valid])
    tq = np.array([float(n.quarter) for n in score])
    bound = float(DECIMAL_TOLERANCE) + 1e-10
    near = abs(np.subtract.outer(aq, tq)) <= bound
    raw = np.array([float(n.duration) if n.duration is not None else np.nan for n in valid])
    complete = np.array([n.written_length is not None for n in score], dtype=bool)
    lengths = np.array(
        [float(n.written_length) if n.written_length is not None else np.nan for n in score]
    )
    return (
        near,
        near & complete & (abs(np.subtract.outer(raw, lengths)) <= bound),
        near & complete & (abs(np.subtract.outer(raw, tq + lengths)) <= bound),
    )


def _maximum(matrix):
    return int(np.sum(maximum_bipartite_matching(csr_matrix(matrix), perm_type="column") >= 0))


def audit_midi(reference, midi):
    """Test both interpretations of MusicNet ``end_beat`` with no fitted shift or scale."""
    a, b = defaultdict(list), defaultdict(list)
    for n in reference.notes:
        a[n.section, n.pitch].append(n)
    for n in midi.notes:
        b[n.section, n.pitch].append(n)
    counts = [0, 0, 0]
    for key in a.keys() & b.keys():
        if key[0] is not None:
            for i, matrix in enumerate(_diagnostic_matrices(a[key], b[key])):
                counts[i] += _maximum(matrix)
    report = dict(
        zip(
            ("section_pitch_onset", "end_beat_as_duration", "end_beat_as_end_coordinate"),
            (tally(v, len(midi.notes), len(reference.notes)) for v in counts),
            strict=True,
        )
    )
    report["midi_diagnostics"] = midi.diagnostics
    return report


def _nominal_midi_rows(midi):
    for note in midi.notes:
        i = bisect.bisect_right(midi.measures, note.quarter, key=lambda bar: bar.start) - 1
        if i >= 0:
            measure = midi.measures[i]
            yield (
                note.pitch,
                note.section,
                i,
                measure.meter,
                note.quarter - measure.start,
                note.written_length,
            )


def _xml_rows(score):
    if score is not None:
        for n in score.notes:
            yield n.pitch, n.section, n.bar, n.meter, n.position, n.duration


def _complete(totals):
    return totals["correct"] > 0 and totals["correct"] == totals["predicted"] == totals["reference"]


def _absolute_grade(prediction, reference, prefix, section):
    predicted = list(_xml_rows(prediction))
    result = {}
    for span in (False, True):
        for by_section in (False, True) if section else (False,):
            columns = [0, 1, 2, 3, 4] if by_section else [0, 2, 3, 4]
            if span:
                columns.append(5)
            name = f"{prefix}_{'section' if by_section else 'pitch'}_{'span' if span else 'onset'}"
            result[name] = _counts(
                (tuple(n[i] for i in columns) for n in predicted),
                (tuple(n[i] for i in columns) for n in reference),
            )
    return result


def grade_nominal_bars(prediction, reference, midi, *, section=True):
    """Use a derived MIDI bar grid only when all source attacks reconcile with CSV."""
    audit = audit_midi(reference, midi) if midi is not None else None
    if midi is None or not midi.measures or not _complete(audit["section_pitch_onset"]):
        return _absolute_grade(None, [], "nominal_absolute_midi", section) | {
            "nominal_midi_bar_coverage": 0,
            "midi_audit": audit,
        }
    rows = list(_nominal_midi_rows(midi))
    return _absolute_grade(prediction, rows, "nominal_absolute_midi", section) | {
        "nominal_midi_bar_coverage": len(rows),
        "midi_audit": audit,
    }


def verify_native_score(reference, path, *, part_map, concert_pitch=False):
    """Check a declared, performance-order MusicXML edition against all CSV onsets.

    Confidence here requires exact pitch and section with complete one-to-one
    coverage across the movement. An independent editorial review must
    establish that the submitted MusicXML represents the source pages.
    """
    score = read_musicxml(path, part_map, concert_pitch=concert_pitch)

    keys = defaultdict(list)
    for n in score.notes:
        keys[n.section, n.pitch].append(float(n.elapsed))
    labels = defaultdict(list)
    for n in reference.notes:
        if n.quarter is not None and n.section is not None:
            labels[n.section, n.pitch].append(float(n.quarter))
    correct = 0
    for key in keys.keys() & labels.keys():
        matches = abs(np.subtract.outer(keys[key], labels[key])) <= float(DECIMAL_TOLERANCE) + 1e-10
        correct += _maximum(matches)
    counts = tally(correct, len(score.notes), len(reference.notes))
    return score if _complete(counts) else None, counts


def grade_native_bars(prediction: WrittenScore | None, native, *, section=True):
    """Compare literal bar, meter and rational note values to a reconciled written score."""
    notes = list(_xml_rows(native))
    return _absolute_grade(
        prediction if native is not None else None, notes, "corroborated_absolute_native", section
    ) | {
        "native_bar_coverage": len(notes),
    }
