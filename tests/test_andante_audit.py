"""Synthetic cases for note matching, symbolic bars and weak MIDI proxies."""

from fractions import Fraction

import mido

from scripts.andante_audit import midi_as_quarters, midi_events, pairs, sample_checks
from scripts.andante_audit_compare import (
    active_roll,
    block_offsets,
    drift_report,
    onset_report,
    ref_boundaries,
)


def note(on, pitch=60, section="Violin", duration=1):
    return {
        "on": Fraction(on),
        "off": Fraction(on) + Fraction(duration),
        "pitch": pitch,
        "section": section,
    }


def test_attacks_are_matched_once_and_sections_remain_distinct():
    predicted = [note(0), note(0), note("1/2", section="Cello")]
    reference = [note(0), note("1/2", section="Violin")]
    assert len(pairs(predicted, reference, Fraction(1, 12), True)) == 1
    assert len(pairs(predicted, reference, Fraction(1, 12), False)) == 2
    result = onset_report(predicted, reference)
    assert result["section_multiplicity"]["matched"] == 1
    assert result["pitch_multiplicity"]["predicted"] == 3
    assert result["unique_pitch"]["predicted"] == 2


def test_bar_drift_accounts_for_pickup_and_global_factor():
    grid = {
        "first_full_bar_tick": 10,
        "first_note_tick": 0,
        "quarter_ticks": 20,
        "bar_ticks": 30,
        "physical_bar_count": 3,
    }
    target = ref_boundaries(grid)
    assert target == [Fraction(0), Fraction(1, 2), Fraction(2), Fraction(7, 2)]
    prediction = [2 * x for x in target]
    assert drift_report(prediction, target, Fraction(1, 2))["max_abs_error_reference_bars"] == 0
    assert drift_report(prediction, target, Fraction(1))["max_abs_error_reference_bars"] > 0


def test_frame_presence_counts_simultaneous_doubles_once_and_clips():
    active = active_roll([note(-1, duration=2), note(0), note(0, pitch=64)], 4, Fraction(1, 2))
    assert active[:, 60].tolist() == [True, True, False, False]
    assert active[:, 64].tolist() == [True, True, False, False]
    assert int(active.sum()) == 4


def test_midi_channels_overlap_and_drum_track_exclusion(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=120)
    meta = mido.MidiTrack([mido.MetaMessage("time_signature", numerator=3, denominator=8)])
    track = mido.MidiTrack(
        [
            mido.MetaMessage("track_name", name="TEST"),
            mido.Message("note_on", channel=0, note=60, velocity=70),
            mido.Message("note_on", channel=1, note=60, velocity=70),
            mido.Message("note_off", channel=0, note=60, time=30),
            mido.Message("note_off", channel=1, note=60, time=30),
        ]
    )
    midi.tracks.extend([meta, track])
    path = tmp_path / "fixture.mid"
    midi.save(path)
    grid = {
        "quarter_ticks": 120,
        "signature": [3, 8],
        "track_sections": {"TEST": "Strings"},
        "first_note_tick": 0,
    }
    events, stats, overlaps = midi_events(path, grid)
    assert len(events) == 2 and overlaps == 0 and stats[1]["note_ons"] == 2
    assert len(midi_as_quarters(events, grid, min_ticks=50)) == 1
    assert midi_as_quarters(events, grid)[1]["off"] == Fraction(1, 2)


def test_sample_crosscheck_does_not_invent_collapsed_unisons():
    grid = {"quarter_ticks": 120, "first_note_tick": 0, "first_full_bar_tick": 60, "bar_ticks": 180}
    sample = {
        "events": [
            {"bar": 2, "offset": "0", "part": "vc1", "pitch": 60},
            {"bar": 2, "offset": "0", "part": "vc2", "pitch": 60},
        ]
    }
    report = sample_checks(
        sample, grid, {"vc1": "Cello", "vc2": "Cello"}, [note("1/2", section="Cello")]
    )
    assert report["sample_notes"] == 2 and report["matched"] == 1
    assert len(report["unmatched_sample"]) == 1


def test_block_alignment_is_posthoc_and_ambiguous_with_no_events():
    grid = {
        "first_note_tick": 0,
        "first_full_bar_tick": 60,
        "bar_ticks": 180,
        "quarter_ticks": 120,
        "physical_bar_count": 2,
    }
    output = block_offsets([], [], grid, block_bars=2, radius_bars=1)
    assert output[0]["tied_best_shifts"] > 1
    assert output[0]["best_f1"] == 0


def test_factor_adjustment_does_not_count_as_strict_meter_grade(tmp_path):
    from scripts.andante_audit_sample import diagnostic

    xml = tmp_path / "prediction.musicxml"
    xml.write_text(
        """<score-partwise><part-list><score-part id="P"><part-name>Test</part-name></score-part></part-list><part id="P"><measure number="1"><attributes><divisions>1</divisions><time><beats>3</beats><beat-type>4</beat-type></time></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>3</duration></note></measure></part></score-partwise>"""
    )
    sample = {
        "coverage": [{"part": "Solo", "bar": 1, "meter": [3, 8]}],
        "events": [
            {
                "part": "Solo",
                "bar": 1,
                "offset": "0",
                "duration": "3/2",
                "pitch": 60,
                "step": "C",
                "alter": 0,
                "octave": 4,
            }
        ],
    }
    grid = {
        "first_note_tick": 0,
        "first_full_bar_tick": 180,
        "bar_ticks": 180,
        "quarter_ticks": 120,
        "physical_bar_count": 1,
    }
    mapping = {"prediction_part_map": {"P": "Solo"}}
    literal = diagnostic(xml, sample, mapping, grid, Fraction(1))
    adjusted = diagnostic(xml, sample, mapping, grid, Fraction(1, 2))
    key = "exact_pitch_time_duration_spelling_ignoring_meter"
    assert literal[key]["matched"] == 0
    assert adjusted[key]["matched"] == 1
    assert "ignoring_meter" in key


def test_source_stability_excludes_nonunique_identifiers():
    from scripts.andante_audit_stability import source_stability

    row = {
        "staff": "Violin",
        "desk": "1",
        "voice": "1",
        "measure": "2",
        "tick": "3",
        "length_ticks": "4",
    }
    same = {**row}
    changed = {**row, "desk": "2"}
    result = source_stability(
        {(1, 60): [row], (2, 60): [row, row]}, {(1, 60): [changed], (2, 60): [same]}
    )
    assert result["unique_shared_keys"] == 1
    assert result["ambiguous_shared_keys_excluded"] == 1
    assert result["same_field_counts_among_unique_shared"]["staff"] == 1
    assert result["same_field_counts_among_unique_shared"]["desk"] == 0


def test_bar_error_map_distinguishes_unmatched_outside_span():
    from scripts.andante_audit_compare import bar_error_map

    predicted = [note(0), note(2, pitch=62), note(5, pitch=65)]
    reference = [note(0), note(2, pitch=64)]
    result = bar_error_map(predicted, reference, [Fraction(0), Fraction(2), Fraction(4)])
    assert result["bars"][0]["matched"] == 1
    assert result["bars"][1]["missed"] == 1
    assert result["bars"][1]["unmatched_predicted"] == 1
    assert result["unmatched_predicted_outside_proxy_span"] == 1
