"""Synthetic controls for the live MusicNet grading conventions."""

from fractions import Fraction

import mido
import numpy as np

from experiments.conductor import Clock
from scripts.beethoven_grade import read_musicxml
from scripts.live_grader import (
    grade_attacks,
    grade_clock,
    grade_musicxml,
    grid_coordinate,
    read_reference,
    summarize,
)
from scripts.live_midi import (
    audit_midi,
    grade_native_bars,
    grade_nominal_bars,
    read_midi,
    verify_native_score,
)
from symphony.score import Attack, Chair

HEADER = "start_time,end_time,instrument,note,start_beat,end_beat,note_value\n"


def _reference(tmp_path, rows, *, frames=None):
    p = tmp_path / "fixture.csv"
    p.write_text(HEADER + rows)
    return read_reference(p, frames=frames)


def _xml(
    tmp_path, *, label="x-12", meter=(6, 8), ticks=48, length=12, filename="constructed.musicxml"
):
    path = tmp_path / filename
    n, d = meter
    first = f"<forward><duration>{ticks}</duration></forward>" if ticks else ""
    path.write_text(f'''<score-partwise version="4.0"><part-list>
    <score-part id="X"><part-name>Flute</part-name></score-part></part-list><part id="X">
    <measure number="{label}"><attributes><divisions>24</divisions><time><beats>{n}</beats>
    <beat-type>{d}</beat-type></time></attributes>{first}
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>{length}</duration></note>
    </measure></part></score-partwise>''')
    return path


def _midi(tmp_path, *, meter=True):
    file = tmp_path / "constructed.mid"
    score = mido.MidiFile(type=1, ticks_per_beat=960)
    if meter:
        score.add_track().append(mido.MetaMessage("time_signature", numerator=6, denominator=8))
    part = score.add_track()
    part.extend(
        (
            mido.Message("program_change", program=73),
            mido.Message("note_on", note=60, velocity=70, time=1920),
            mido.Message("note_on", note=60, velocity=0, time=480),
        )
    )
    score.save(file)
    return read_midi(file)


def test_exact_elapsed_onset_and_span_keep_unrepresentable_rows(tmp_path):
    ref = _reference(
        tmp_path,
        "0,440,74,60,0.33333,0.33333,Half\n"
        "0,440,69,60,0.33333,0.33333,Triplet\n"
        "900,1350,74,60,0.27,0.333333,Triplet\n",
    )
    xml = _xml(tmp_path, ticks=8, length=8)
    result = grade_musicxml(xml, ref, part_map={"X": (0, 1)}, section=False)
    assert result["elapsed_pitch_span"]["correct"] == 1
    assert result["elapsed_pitch_span"]["reference"] == 3
    assert result["elapsed_pitch_span"]["predicted"] == 1
    assert result["elapsed_pitch_named_span"]["correct"] == 1
    section = grade_musicxml(xml, ref, part_map={"X": (0, 1)})
    assert section["elapsed_section_span"]["correct"] == 1
    assert section["elapsed_section_named_span"]["correct"] == 0
    assert ref.diagnostics["onsets_off_export_grid"] == 1
    assert grid_coordinate(Fraction("0.005")) == 0
    assert grid_coordinate(Fraction("0.0050001")) is None
    assert grid_coordinate(Fraction("-0.001")) is None
    assert grid_coordinate(Fraction("0.99999")) == 1


def test_elapsed_seconds_are_independent_of_written_coverage(tmp_path):
    ref = _reference(
        tmp_path, "44100,50001,74,60,2,0.5,Eighth\n88200,96000,999,60,3,1,Quarter\n", frames=80000
    )
    attack = Attack(1.075, 1.25, 60, Chair(0), 64, 0.5, 0.5)
    metrics = grade_attacks([attack], ref)
    assert metrics["section100"]["correct"] == 1
    assert metrics["section50"]["correct"] == 0
    assert metrics["pitch100"]["reference"] == 1
    assert grade_musicxml(None, ref)["elapsed_pitch_onset"]["reference"] == 2
    assert ref.diagnostics["unmapped_programs"] == {"999": 1}
    assert grade_attacks([attack], ref, section=False).keys() == {"pitch50", "pitch100"}
    map_time = Clock(np.array([0.0, 1.5]), np.array([0.0, 3.0]), np.array([0.0, 3.0]), ((6, 8),))
    assert grade_clock(map_time, ref)["clock_within_eighth_quarter"]["correct"] == 1


def test_end_beat_is_checked_against_length_and_endpoint(tmp_path):
    ref = _reference(tmp_path, "44100,56000,74,60,2,0.5,Eighth\n")
    midi = _midi(tmp_path)
    assert midi.notes[0].quarter == 2
    assert midi.notes[0].written_length == Fraction(1, 2)
    checks = audit_midi(ref, midi)
    assert checks["section_pitch_onset"]["correct"] == 1
    assert checks["end_beat_as_duration"]["correct"] == 1
    assert checks["end_beat_as_end_coordinate"]["correct"] == 0
    alternative = _reference(tmp_path, "44100,56000,74,60,2,2.5,Eighth\n")
    checks = audit_midi(alternative, midi)
    assert checks["end_beat_as_duration"]["correct"] == 0
    assert checks["end_beat_as_end_coordinate"]["correct"] == 1
    wrong_origin = _reference(tmp_path, "44100,56000,74,60,1,0.5,Eighth\n")
    assert audit_midi(wrong_origin, midi)["section_pitch_onset"]["correct"] == 0


def test_midi_and_native_scope_keep_literal_meter_independent(tmp_path):
    ref = _reference(tmp_path, "44100,56000,74,60,2,0.5,Eighth\n")
    path = _xml(tmp_path, filename="native.musicxml")
    native, checks = verify_native_score(ref, path, part_map={"X": (0, 1)}, concert_pitch=True)
    assert checks["correct"] == 1
    assert native.measures[0].label == "x-12"
    path = _xml(tmp_path, meter=(3, 4), label="another", filename="prediction.musicxml")
    prediction = read_musicxml(path, {"X": (0, 1)})
    assert grade_musicxml(path, ref)["elapsed_pitch_span"]["correct"] == 1
    report = grade_native_bars(prediction, native, section=False)
    assert report["corroborated_absolute_native_pitch_span"]["correct"] == 0
    assert report["native_bar_coverage"] == 1
    nominal = grade_nominal_bars(prediction, ref, _midi(tmp_path), section=False)
    assert nominal["nominal_midi_bar_coverage"] == 1
    assert nominal["nominal_absolute_midi_pitch_onset"]["correct"] == 0
    missing_meter = grade_nominal_bars(prediction, ref, _midi(tmp_path, meter=False), section=False)
    assert missing_meter["nominal_midi_bar_coverage"] == 0
    incomplete = _reference(
        tmp_path, "44100,56000,74,60,2,0.5,Eighth\n44100,56000,69,60,2,0.5,Eighth\n"
    )
    assert verify_native_score(incomplete, path, part_map={"X": (0, 1)})[0] is None


def test_optional_unavailable_bar_scope_is_reported_as_no_coverage():
    rows = [{"id": "a", "work": "X"}, {"id": "b", "work": "X"}, {"id": "c", "work": "Y"}]
    unavailable = grade_native_bars(None, None, section=False)
    sample = {
        "ungrouped": {
            "original": dict.fromkeys("abc", unavailable),
            "ranked": dict.fromkeys("abc", unavailable),
        }
    }
    result = summarize(sample, rows)["ungrouped"]["work_balanced"][
        "corroborated_absolute_native_pitch_span"
    ]
    assert result["works"] == 0
    assert result["mean_f1"] is None


def test_midi_gate_agreement_is_not_a_written_duration_label(tmp_path):
    ref = _reference(tmp_path, "0,22050,74,60.0,0,0.5,Quarter\n0,22050,69,60,0,0.5,Quarter\n")
    score = grade_musicxml(_xml(tmp_path, ticks=0, length=24), ref, section=False)
    assert score["elapsed_pitch_onset"]["correct"] == 1
    assert score["elapsed_pitch_span"]["correct"] == 0
    assert score["elapsed_pitch_named_span"]["correct"] == 1
    assert ref.diagnostics["gate_over_named_median"] == 0.5
    assert ref.diagnostics["gate_ratio_suspect"]
    assert ref.diagnostics["same_pitch_grid_surplus"] == 1


def test_bad_row_cannot_drop_other_notes_or_reduce_the_denominator(tmp_path):
    ref = _reference(
        tmp_path,
        "0,4410,74,60,0,1,Quarter\n0,4410,74,60,0,1\n0,4410,74,NaN,0,1,Quarter\n0,4410,74,60,0,1,Quarter,x\n",
    )
    score = grade_musicxml(_xml(tmp_path, ticks=0, length=24), ref, section=False)
    assert score["elapsed_pitch_span"]["correct"] == 1
    assert score["elapsed_pitch_span"]["reference"] == 4
    assert ref.diagnostics["malformed_symbolic_rows"] == 3
    assert ref.diagnostics["covered_acoustic_attacks"] == 4


def test_no_acoustic_timestamps_means_no_acoustic_grade(tmp_path):
    def entry(frames):
        ref = _reference(tmp_path, "44100,50000,74,60,2,0.5,Eighth\n", frames=frames)
        attack = Attack(1, 1.1, 60, Chair(0), 64, 1.0, 1.0)
        return grade_attacks([attack], ref, section=False) | grade_clock(None, ref)

    rows = [{"id": "a", "work": "A"}, {"id": "b", "work": "A"}, {"id": "c", "work": "B"}]
    recordings = {"a": entry(48000), "b": entry(1000), "c": entry(1000)}
    report = summarize({"m": {"original": recordings, "ranked": recordings}}, rows)["m"]
    assert report["work_balanced"]["pitch100"]["works"] == 1
    assert report["work_balanced"]["pitch100"]["mean_f1"] == 1.0
    assert report["work_balanced"]["clock_within_half_quarter"]["recordings"] == 1
    assert report["paired_work_differences"]["pitch100"]["recordings"] == 1
    assert "pitch100" not in report["per_work"]["B"]
