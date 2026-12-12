"""Read local URMP performance annotations and score MIDI for grading."""

import argparse
import bisect
import hashlib
import json
import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import mido
import numpy as np

from orchestra.parts import PARTS
from symphony.score import PPQ, Attack, Chair

from .beethoven_grade import Measure, WrittenNote, WrittenScore
from .chamber_data import DEVELOPMENT, INSTRUMENTS, panels, reference_files

NOTE_FILENAME = re.compile(r"Notes_(\d+)_([a-z]+)_(\d\d)_.+\.txt")
MIDI_NAME = re.compile(r"Sco_(\d\d)_.+\.mid")
DIAGNOSTIC_PPQ = 96
GRACE_CANDIDATE_QUARTERS = Fraction(1, 8)
SHIFT_CONTROLS = tuple(range(-12, 13))
CHAIR_PROGRAMS = frozenset(PARTS[i].gm for i in INSTRUMENTS.values())


class MidiLayoutError(ValueError):
    """The available score does not establish a unique roster-to-track layout."""


@dataclass(frozen=True)
class _PerformanceTrack:
    attacks: tuple[Attack, ...]
    cents: tuple[float, ...]


@dataclass(frozen=True)
class MidiNote:
    chair: Chair
    pitch: int
    start: Fraction
    stop: Fraction | None
    release_ambiguous: bool = False

    @property
    def duration(self):
        return self.stop - self.start if self.stop is not None else None


@dataclass(frozen=True)
class MidiReference:
    notes: tuple[MidiNote, ...]
    measures: tuple[Measure, ...]
    corroborated_bars: frozenset[int]
    signatures: tuple[tuple[Fraction, tuple[int, int]], ...]
    tempos: tuple[tuple[Fraction, int], ...]
    diagnostics: dict

    def playback_time(self, at):
        """Use the score's own MIDI tempo events without estimating a mapping."""
        if not self.tempos:
            return None
        time = 0.0
        for i, (start, tempo) in enumerate(self.tempos):
            end = self.tempos[i + 1][0] if i + 1 < len(self.tempos) else at
            if at <= start:
                break
            time += float(min(end, at) - start) * tempo / 1e6
        return time


@dataclass(frozen=True)
class ChamberReference:
    recording: str
    work: str
    chairs: tuple[Chair, ...]
    attacks: tuple[Attack, ...]
    midi: MidiReference
    written: WrittenScore
    diagnostics: dict

    @property
    def part_map(self):
        return {chair.code: (chair.section, chair.desk) for chair in self.chairs}


def chairs_for(instruments):
    seen = Counter()
    chairs = []
    for tag in instruments:
        section = INSTRUMENTS[tag]
        seen[section] += 1
        chairs.append(Chair(section, seen[section]))
    return tuple(chairs)


def read_performance_notes(path, chair):
    """Read audio-file seconds and nearest MIDI pitch from annotated hertz."""
    attacks, cents = [], []
    with Path(path).open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                start, hz, duration = map(float, line.split())
                if not math.isfinite(hz) or hz <= 0:
                    raise ValueError("Nonpositive frequency")
                semitones = 69 + 12 * math.log2(hz / 440)
                pitch = math.floor(semitones + 0.5)
                attack = Attack(start, start + duration, pitch, chair, 64, 1.0, 1.0)
            except ValueError as exc:
                raise ValueError(f"Invalid URMP note at {Path(path).name}:{number}") from exc
            attacks.append(attack)
            cents.append(100 * (semitones - pitch))
    ordered = sorted(zip(attacks, cents), key=lambda x: x[0].start)
    return _PerformanceTrack(tuple(a for a, _ in ordered), tuple(c for _, c in ordered))


def _midi_track(track):
    elapsed = 0
    notes, open_notes = [], defaultdict(deque)
    channels, programs, controls = set(), [], Counter()
    metadata = {"time_signature": [], "set_tempo": [], "key_signature": [], "end_of_track": []}
    diagnostics = Counter()
    conflicts = set()
    onset_id = 0
    for event in track:
        elapsed += event.time
        if event.type in metadata:
            metadata[event.type].append((elapsed, event))
        elif event.type == "program_change":
            programs.append((elapsed, event.channel, event.program))
        elif event.type == "control_change":
            controls[event.control] += 1
        elif event.type == "pitchwheel":
            diagnostics["pitch_wheel_events"] += 1
        if event.type not in ("note_on", "note_off"):
            continue
        key = event.channel, event.note
        queue = open_notes[key]
        if event.type == "note_on" and event.velocity:
            channels.add(event.channel)
            if queue:
                conflicts.update(i for _, i in queue)
                conflicts.add(onset_id)
                diagnostics["overlapping_same_pitch_starts"] += 1
            queue.append((elapsed, onset_id))
            onset_id += 1
        elif queue:
            start, i = queue.popleft()
            notes.append((start, elapsed, event.note, i))
            diagnostics["zero_length_notes"] += elapsed == start
        else:
            diagnostics["orphan_note_offs"] += 1
    for (_, pitch), queue in open_notes.items():
        for start, i in queue:
            notes.append((start, None, pitch, i))
            diagnostics["unreleased_notes"] += 1
    return notes, channels, programs, controls, diagnostics, metadata, conflicts


def _consolidate(events, field):
    combined = defaultdict(set)
    for tick, raw in events:
        combined[tick].add(field(raw))
    return tuple(sorted((t, v) for t, values in combined.items() for v in values)), tuple(
        sorted(t for t, values in combined.items() if len(values) > 1)
    )


def _bar_grid(signatures, end):
    if not signatures or signatures[0][0] != 0:
        return (
            (),
            frozenset(),
            {
                "origin": "missing_meter_at_tick_zero",
                "meter_change_inside_nominal_bar": [],
                "first_bar_downbeat_corroborated": False,
            },
        )
    measures, forced_breaks = [], []
    for i, (at, meter) in enumerate(signatures):
        width = Fraction(4 * meter[0], meter[1])
        upcoming = i + 1 < len(signatures)
        boundary = signatures[i + 1][0] if upcoming else end
        while at < boundary:
            length = min(width, boundary - at) if upcoming else width
            if length < width:
                forced_breaks.append(at + length)
            measures.append(Measure(str(len(measures)), meter, at, length, Fraction(0)))
            at += length
    # A later signature at a whole-bar boundary corroborates a consistent
    # phase from zero. MIDI lacks an explicit pickup or a measure number.
    consistent = len(signatures) > 1 and not forced_breaks
    corroborated = frozenset(range(len(measures))) if consistent else frozenset()
    return (
        tuple(measures),
        corroborated,
        {
            "origin": "time_signature_at_tick_zero",
            "meter_change_inside_nominal_bar": [str(x) for x in forced_breaks],
            "first_bar_downbeat_corroborated": consistent,
        },
    )


def _grid_diagnostics(notes, measures, corroborated, tpq):
    durations = [n.duration for n in notes if n.duration is not None and n.duration > 0]
    duration_distribution = Counter(x.denominator for x in durations)
    starts = [n.start for n in notes]
    onset_distribution = Counter(x.denominator for x in starts)
    usable = [n for n in notes if n.duration and not n.release_ambiguous]
    diagnostics = {
        "notes": len(notes),
        "positive_midi_durations": len(durations),
        "unambiguous_midi_durations": len(usable),
        "first_midi_onset_quarters": str(min(starts)) if starts else None,
        "last_positive_midi_release_quarters": str(max(n.stop for n in notes if n.stop is not None))
        if durations
        else None,
        "midi_onset_denominators": dict(sorted(onset_distribution.items())),
        "midi_duration_denominators": dict(sorted(duration_distribution.items())),
        "off_standard_grid_onsets": sum(DIAGNOSTIC_PPQ % x.denominator != 0 for x in starts),
        "off_standard_grid_durations": sum(DIAGNOSTIC_PPQ % x.denominator != 0 for x in durations),
        "off_export_grid_onsets": sum(PPQ % x.denominator != 0 for x in starts),
        "off_export_grid_durations": sum(PPQ % x.denominator != 0 for x in durations),
        "export_grid_unambiguous_spans": sum(
            PPQ % n.start.denominator == 0 and PPQ % n.duration.denominator == 0 for n in usable
        ),
        "short_note_grace_candidates": sum(d < GRACE_CANDIDATE_QUARTERS for d in durations),
        "short_candidate_threshold_quarters": str(GRACE_CANDIDATE_QUARTERS),
        "standard_grid_ticks_per_quarter": DIAGNOSTIC_PPQ,
        "export_grid_ticks_per_quarter": PPQ,
        "source_ticks_per_quarter": tpq,
        "nominal_bars": len(measures),
        "corroborated_bars": len(corroborated),
        "written_pickup_flag_available": False,
        "repeat_notation_available": False,
        "grace_notation_available": False,
    }
    return diagnostics


def read_midi(path, chairs):
    """Read score tracks in roster order. Preserve MIDI ticks as exact fractions."""
    midi = mido.MidiFile(path)
    tpq = midi.ticks_per_beat
    if midi.type not in (0, 1) or tpq <= 0:
        raise MidiLayoutError("Expected synchronous URMP score MIDI with ticks per quarter")
    metadata = defaultdict(list)
    tracks, notes = [], []
    for index, track in enumerate(midi.tracks):
        raw, channels, programs, controls, diagnostics, events, conflicts = _midi_track(track)
        for kind, values in events.items():
            metadata[kind].extend(values)
        if not raw:
            channels.update(channel for _, channel, _ in programs)
            if not channels:
                continue
        if len(channels) != 1 or len(tracks) >= len(chairs):
            raise MidiLayoutError(f"Unexpected MIDI track layout in {Path(path).name}")
        chair = chairs[len(tracks)]
        channel = next(iter(channels))
        if channel != len(tracks) or any(c != channel for _, c, _ in programs):
            raise MidiLayoutError(f"URMP channel and track order disagree for {chair.code}")
        # Some scores use the same keyboard or ensemble patch for everyone.
        # A specific named orchestral patch provides independent evidence.
        if any(p in CHAIR_PROGRAMS and p != chair.part.gm for _, _, p in programs):
            raise MidiLayoutError(f"MIDI program contradicts the supplied roster for {chair.code}")
        tracks.append(
            {
                "track": index,
                "title": track.name,
                "chair": chair.code,
                "channel": next(iter(channels)),
                "programs": programs,
                "conventional_program_present": any(p[-1] == chair.part.gm for p in programs),
                "control_changes": dict(controls),
                "note_diagnostics": dict(diagnostics),
            }
        )
        for start, stop, pitch, serial in sorted(raw, key=lambda a: (a[0], a[3])):
            notes.append(
                MidiNote(
                    chair,
                    pitch,
                    Fraction(start, tpq),
                    Fraction(stop, tpq) if stop is not None else None,
                    serial in conflicts,
                )
            )
    if len(tracks) != len(chairs):
        raise MidiLayoutError(
            f"Expected {len(chairs)} note tracks in {Path(path).name}, found {len(tracks)}"
        )
    time_events, time_conflicts = _consolidate(
        metadata["time_signature"], lambda e: (e.numerator, e.denominator)
    )
    tempo_events, tempo_conflicts = _consolidate(metadata["set_tempo"], lambda e: e.tempo)
    key_events, key_conflicts = _consolidate(metadata["key_signature"], lambda e: e.key)
    invalid_time = any(min(s) <= 0 for _, s in time_events)
    invalid_tempo = any(s <= 0 for _, s in tempo_events)
    signatures = (
        tuple(
            (Fraction(t, tpq), s)
            for i, (t, s) in enumerate(time_events)
            if i == 0 or s != time_events[i - 1][1]
        )
        if not time_conflicts and not invalid_time
        else ()
    )
    tempos = (
        tuple((Fraction(t, tpq), s) for t, s in tempo_events)
        if not tempo_conflicts and not invalid_tempo
        else ()
    )
    if not tempo_conflicts and not invalid_tempo and (not tempos or tempos[0][0] != 0):
        tempos = ((Fraction(0), 500000), *tempos)
    latest = max((max(n.start + Fraction(1, tpq), n.stop or 0) for n in notes), default=Fraction(0))
    end = max((q for q, _ in signatures), default=latest)
    measures, corroborated, grid_report = _bar_grid(signatures, max(end, latest))
    report = (
        _grid_diagnostics(notes, measures, corroborated, tpq)
        | grid_report
        | {
            "score_midi_layout_supported": True,
            "tracks": tracks,
            "midi_format": midi.type,
            "midi_channel_order_corroborates_track_order": [t["channel"] for t in tracks]
            == list(range(len(tracks))),
            "meter_events": [[str(t), list(s)] for t, s in signatures],
            "all_declared_meter_events": [[str(Fraction(t, tpq)), list(s)] for t, s in time_events],
            "tempo_events_microseconds_per_quarter": [[str(t), s] for t, s in tempos],
            "key_events": [[str(Fraction(t, tpq)), s] for t, s in key_events],
            "conflicting_meter_event_ticks": list(time_conflicts),
            "conflicting_tempo_event_ticks": list(tempo_conflicts),
            "conflicting_key_event_ticks": list(key_conflicts),
            "invalid_meter_event": invalid_time,
            "invalid_tempo_event": invalid_tempo,
            "midi_end_of_track_quarters": [
                str(Fraction(t, tpq)) for t, _ in metadata["end_of_track"]
            ],
        }
    )
    return MidiReference(tuple(notes), measures, corroborated, signatures, tempos, report)


def locate_midi(midi, start):
    i = bisect.bisect_right(midi.measures, start, key=lambda b: b.start) - 1
    if i < 0:
        return None
    measure = midi.measures[i]
    return i, measure.meter, start - measure.start + measure.offset


def _written_reference(midi, chairs):
    measures = midi.measures
    notes = []
    for n in midi.notes:
        location = locate_midi(midi, n.start)
        if location is None or n.duration is None or n.duration <= 0 or n.release_ambiguous:
            continue
        bar, meter, offset = location
        notes.append(
            WrittenNote(
                Fraction(n.pitch),
                n.chair.section,
                n.chair.desk,
                bar,
                meter,
                offset,
                n.duration,
                n.start,
                n.chair.code,
            )
        )
    mapping = {c.code: (c.section, c.desk) for c in chairs}
    names = {c.code: c.label for c in chairs}
    return WrittenScore(tuple(notes), measures, mapping, names, {})


def _lcs(a, b):
    values = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    for i, pitch in enumerate(a, 1):
        before = values[i - 1]
        values[i, 1:] = np.maximum.accumulate(np.maximum(before[1:], before[:-1] + (b == pitch)))
    return values


def _sequence_agreement(a, b):
    forward = _lcs(a, b)
    backward = _lcs(a[::-1], b[::-1])[::-1, ::-1]
    length = int(forward[-1, -1])
    possible = (a[:, None] == b) & (forward[:-1, :-1] + 1 + backward[1:, 1:] == length)
    # A score note is forced only when all maximum-length paths use it and
    # all use the same annotation. Repeated pitches can leave alternatives.
    may_skip = (forward[:-1, :] + backward[1:, :] == length).any(axis=1)
    i = np.flatnonzero(~may_skip & (possible.sum(axis=1) == 1))
    return length, [(int(j), int(np.flatnonzero(possible[j])[0])) for j in i]


def _track_alignment(track, notes, midi, *, shift_controls):
    a = np.asarray([n.pitch for n in notes], dtype=int)
    b = np.asarray([n.pitch for n in track.attacks], dtype=int)
    matched, forced = _sequence_agreement(a, b)
    drift = (
        [abs(midi.playback_time(notes[i].start) - track.attacks[j].start) for i, j in forced]
        if midi.tempos
        else []
    )
    report = {
        "performance_attacks": len(b),
        "midi_attacks": len(a),
        "ordered_pitch_matches": matched,
        "forced_ordered_pairs": len(forced),
        "matched_but_ambiguous_pairs": matched - len(forced),
        "median_absolute_unaligned_playback_onset_seconds": float(np.median(drift))
        if drift
        else None,
        "played_frequency_near_pitch_boundary": sum(abs(v) >= 35 for v in track.cents),
        "median_frequency_residual_cents": float(np.median(track.cents)) if track.cents else None,
    }
    if shift_controls:
        report["midi_vs_hz_semitone_offset_controls"] = {
            str(k): matched if not k else int(_lcs(a, b + k)[-1, -1]) for k in SHIFT_CONTROLS
        }
    return report


def _instrument_tag(row, path, tag):
    """Apply one externally auditable catalogue correction in the grader only.

    The third track on URMP 15 has a repeated trumpet suffix. The anonymous
    roster was fixed before predictions, and the score specifies GM 57 on
    that track. Keep the observations intact and scope the exception to the
    exact released recording manifest and annotation bytes.
    """
    if (
        row["id"] == "15"
        and tuple(row["instruments"]) == ("tpt", "tpt", "tbn")
        and path.name == "Notes_3_tpt_15_Surprise.txt"
        and tag == "tpt"
        and _sha256(path) == "cf1bf1f0cfcbaff724da95a734c9a20b83d3f4f6251ba9745e527dab2a65ad58"
        and any(
            f["path"] == "15_Surprise_tpt_tpt_tbn/Notes_3_tpt_15_Surprise.txt"
            and f.get("git_blob") == "b1dda03e4704f8ce0129debf609e11c0957c08b2"
            for f in row["files"]
        )
    ):
        return "tbn"
    return tag


def _reference_paths(row, root):
    note_paths, midi_paths = {}, []
    for path in reference_files(row, Path(root), False):
        if match := NOTE_FILENAME.fullmatch(path.name):
            i, tag, identifier = match.groups()
            i = int(i) - 1
            if (
                identifier != row["id"]
                or not 0 <= i < len(row["instruments"])
                or row["instruments"][i] != _instrument_tag(row, path, tag)
                or i in note_paths
            ):
                raise ValueError(f"URMP annotation path disagrees with roster: {path.name}")
            note_paths[i] = path
        elif (match := MIDI_NAME.fullmatch(path.name)) and match[1] == row["id"]:
            midi_paths.append(path)
        else:
            raise ValueError(f"Unexpected URMP grading file: {path.name}")
    if len(note_paths) != len(row["instruments"]) or len(midi_paths) != 1:
        raise ValueError(f"Expected complete performance annotations and one score for {row['id']}")
    return [note_paths[i] for i in range(len(note_paths))], midi_paths[0]


def _sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_reference(row, root, *, shift_controls=True):
    """Load only the supplied row from an explicit local root, with digest checks."""
    note_paths, midi_path = _reference_paths(row, root)
    chairs = chairs_for(row["instruments"])
    tracks = [read_performance_notes(path, c) for path, c in zip(note_paths, chairs, strict=True)]
    try:
        midi = read_midi(midi_path, chairs)
    except MidiLayoutError as exc:
        midi = MidiReference(
            (),
            (),
            frozenset(),
            (),
            (),
            {
                "score_midi_layout_supported": False,
                "score_midi_layout_error": str(exc),
            },
        )
    alignments = {
        chair.code: _track_alignment(
            t, [n for n in midi.notes if n.chair == chair], midi, shift_controls=shift_controls
        )
        for chair, t in zip(chairs, tracks, strict=True)
    }
    if shift_controls and midi.diagnostics.get("score_midi_layout_supported"):
        uncertain = []
        for name, summary in alignments.items():
            if not summary["performance_attacks"] and not summary["midi_attacks"]:
                continue
            votes = summary["midi_vs_hz_semitone_offset_controls"]
            if votes["0"] <= max(v for k, v in votes.items() if k != "0"):
                uncertain.append(name)
        if uncertain:
            # Never transpose, permute or drop a desk to make an export match.
            midi = MidiReference(
                (),
                (),
                frozenset(),
                (),
                (),
                {
                    **midi.diagnostics,
                    "score_midi_layout_supported": False,
                    "score_midi_layout_error": f"Concert pitch is ambiguous for {uncertain}",
                },
            )
    report = {
        "recording": row["id"],
        "work": row["work"],
        "performance_midi_ordered_pitch_agreement": alignments,
        "midi": midi.diagnostics,
        "sha256": {path.name: _sha256(path) for path in [*note_paths, midi_path]},
    }
    attacks = tuple(sorted((a for t in tracks for a in t.attacks), key=lambda a: a.start))
    return ChamberReference(
        row["id"], row["work"], chairs, attacks, midi, _written_reference(midi, chairs), report
    )


def development_audit(root=DEVELOPMENT):
    recordings = {
        row["id"]: load_reference(row, root, shift_controls=True).diagnostics
        for row in panels()["dev"]
    }
    tracks = [
        t
        for r in recordings.values()
        for t in r["performance_midi_ordered_pitch_agreement"].values()
    ]
    agreements = (
        "performance_attacks",
        "midi_attacks",
        "ordered_pitch_matches",
        "forced_ordered_pairs",
        "matched_but_ambiguous_pairs",
        "played_frequency_near_pitch_boundary",
    )
    grids = (
        "off_standard_grid_onsets",
        "off_standard_grid_durations",
        "off_export_grid_onsets",
        "off_export_grid_durations",
        "export_grid_unambiguous_spans",
        "short_note_grace_candidates",
    )
    pooled = {k: sum(t[k] for t in tracks) for k in agreements} | {
        k: sum(r["midi"].get(k, 0) for r in recordings.values()) for k in grids
    }
    pooled["works"] = len({r["work"] for r in recordings.values()})
    pooled["recordings"] = len(recordings)
    pooled["midi_tracks"] = len(tracks)
    pooled["nominal_bar_attacks"] = sum(
        r["midi"].get("notes", 0) for r in recordings.values() if r["midi"].get("nominal_bars")
    )
    pooled["corroborated_bar_attacks"] = sum(
        r["midi"].get("notes", 0)
        for r in recordings.values()
        if r["midi"].get("first_bar_downbeat_corroborated")
    )
    pooled["tracks_with_zero_as_unique_best_offset"] = sum(
        all(scores["0"] > v for k, v in scores.items() if k != "0")
        for t in tracks
        if (scores := t["midi_vs_hz_semitone_offset_controls"])
    )
    return {"split": "development", "pooled": pooled, "recordings": recordings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=DEVELOPMENT, help="Local development annotations"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/chamber-grader/development-audit.json")
    )
    args = parser.parse_args()
    report = development_audit(args.root)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Audited {len(report['recordings'])} development recordings in {args.output}")


if __name__ == "__main__":
    main()
