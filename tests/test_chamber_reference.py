"""Synthetic, score-independent controls for the URMP grader."""

import hashlib
from fractions import Fraction
from pathlib import Path

import mido
import pytest

from scripts.chamber_data import DEVELOPMENT, panels
from scripts.chamber_metrics import grade_attacks, grade_musicxml, summarize_panel
from scripts.chamber_reference import development_audit, load_reference, read_midi
from symphony.engraving import write_musicxml
from symphony.score import Attack, Bar, Chair, Score, Written


def _midi(path, series, meter=(6, 8), change_at=None):
    score = mido.MidiFile(type=1, ticks_per_beat=960)
    meta = score.add_track("Score metadata")
    if meter:
        meta.append(mido.MetaMessage("time_signature", numerator=meter[0], denominator=meter[1]))
    meta.append(mido.MetaMessage("set_tempo", tempo=750000))
    if change_at is not None:
        meta.append(mido.MetaMessage("time_signature", numerator=2, denominator=4, time=change_at))
    for i, events in enumerate(series):
        part = score.add_track()
        part.append(mido.Message("program_change", program=1, channel=i))
        for dt, pitch, velocity in events:
            part.append(mido.Message("note_on", channel=i, time=dt, note=pitch, velocity=velocity))
    score.save(path)


def _manifest(paths, instruments):
    files = [{"path": "synthetic/AuMix_unused.wav"}]
    for path in paths:
        payload = path.read_bytes()
        files.append(
            {
                "path": f"synthetic/{path.name}",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return {"id": "99", "work": "Synthetic", "instruments": instruments, "files": files}


def _reference(tmp_path, *, change_at=2880):
    p = tmp_path / "Notes_1_vn_99_Synthetic.txt"
    q = tmp_path / "Notes_2_vn_99_Synthetic.txt"
    midi = tmp_path / "Sco_99_Synthetic_vn_vn.mid"
    p.write_text("1.000\t\t261.6256\t\t0.500\n")
    q.write_text("1.025\t\t261.6256\t\t0.500\n")
    _midi(midi, [[(320, 60, 85), (480, 60, 0)]] * 2, change_at=change_at)
    # Manifest presentation order can differ from numbered performance parts.
    return load_reference(_manifest([midi, q, p], ["vn", "vn"]), tmp_path)


def _attack(start, *, pitch=60, section=8, desk=1):
    return Attack(start, start + 0.4, pitch, Chair(section, desk), 64, 0.75, 0.75)


def test_performance_scoring_preserves_unisons_and_unengraved_attacks(tmp_path):
    reference = _reference(tmp_path)
    assert tuple(n.chair for n in reference.attacks) == (Chair(8, 1), Chair(8, 2))
    assert {n.pitch for n in reference.attacks} == {60}
    attacks = (_attack(1.0, desk=1), _attack(1.025, desk=1), _attack(1.025, pitch=59, desk=2))
    # A Score holds all acoustic candidates even when the XML omits them.
    score = Score((Bar(0, 72, 6, 8),), ((0, 0.0), (72, 3.0)), attacks, ())
    actual = grade_attacks(score, reference)
    assert actual == grade_attacks(list(attacks), reference)
    assert [actual["section100"][k] for k in ("correct", "predicted", "reference")] == [2, 3, 2]
    assert actual["desk100"]["correct"] == 1
    assert actual["by_desk"]["S08D02"]["pitch100"]["predicted"] == 1
    failed = grade_attacks(None, reference)
    assert failed["section100"]["reference"] == 2
    assert failed["desk100"]["predicted"] == 0
    assert failed["by_desk"]["S08D02"]["pitch100"]["reference"] == 1
    assert failed["by_desk"]["S08D02"]["pitch100"]["predicted"] == 0


def test_performance_tolerances_use_fixed_absolute_time(tmp_path):
    reference = _reference(tmp_path)
    predicted = [_attack(1.1, desk=1), _attack(1.125, desk=2), _attack(1.025, section=5)]
    report = grade_attacks(predicted, reference)
    assert report["section100"]["correct"] == 2
    assert report["section50"]["correct"] == 0
    assert report["pitch50"]["correct"] == 1
    assert report["by_section"]["5"]["pitch100"]["reference"] == 0
    assert (
        grade_attacks([_attack(2.0), _attack(2.025, desk=2)], reference)["section100"]["correct"]
        == 0
    )


def _xml(tmp_path, *, meter=(6, 8), position=2, duration=3, desk=2, part_id=None):
    if not part_id:
        part_id = f"S08D{desk:02d}"
    a, b = meter
    path = tmp_path / "pred.xml"
    path.write_text(f'''<score-partwise version="4.0">
      <part-list><score-part id="{part_id}"><part-name>Any part name</part-name></score-part></part-list>
      <part id="{part_id}"><measure number="arbitrary-label">
      <attributes><divisions>6</divisions><time><beats>{a}</beats><beat-type>{b}</beat-type></time></attributes>
      <forward><duration>{position}</duration></forward>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>{duration}</duration></note>
      </measure></part></score-partwise>''')
    return path


def test_written_exact_fractions_and_meter_have_separate_credit(tmp_path):
    reference = _reference(tmp_path)
    score = _xml(tmp_path)
    report = grade_musicxml(score, reference)
    assert report["elapsed_section_onset"]["correct"] == 1
    assert report["elapsed_desk_span"]["correct"] == 1
    assert report["nominal_absolute_section_span"]["correct"] == 1
    assert report["corroborated_absolute_section_span"]["reference"] == 2
    assert reference.written.notes[0].elapsed == Fraction(1, 3)
    assert reference.written.notes[0].duration == Fraction(1, 2)
    assert reference.midi.playback_time(Fraction(1, 3)) == pytest.approx(0.25)
    wrong_meter = grade_musicxml(_xml(tmp_path, meter=(3, 4)), reference)
    assert wrong_meter["elapsed_section_span"]["correct"] == 1
    assert wrong_meter["nominal_absolute_section_onset"]["correct"] == 0
    wrong_span = grade_musicxml(_xml(tmp_path, duration=2), reference)
    assert wrong_span["elapsed_section_onset"]["correct"] == 1
    assert wrong_span["elapsed_section_span"]["correct"] == 0
    wrong_onset = grade_musicxml(_xml(tmp_path, position=3), reference)
    assert wrong_onset["elapsed_section_onset"]["correct"] == 0
    missing_part = grade_musicxml(None, reference)
    assert missing_part["nominal_absolute_section_span"]["predicted"] == 0
    assert missing_part["nominal_absolute_section_span"]["reference"] == 2


def test_written_coverage_and_custom_part_map(tmp_path):
    reference = _reference(tmp_path, change_at=2400)
    generic = _xml(tmp_path, part_id="other")
    with pytest.raises(ValueError, match="Provide a part map"):
        grade_musicxml(generic, reference)
    explicit = grade_musicxml(generic, reference, part_map={"other": (8, 1)})
    assert explicit["nominal_absolute_desk_span"]["correct"] == 1
    assert explicit["corroborated_absolute_section_onset"]["reference"] == 0
    assert explicit["written_coverage"]["reference_attacks_without_corroborated_bar"] == 2
    assert reference.midi.diagnostics["meter_change_inside_nominal_bar"] == ["5/2"]


def test_symphony_concert_export_grades_only_present_notes(tmp_path):
    reference = _reference(tmp_path)
    attacks = (_attack(1.0, desk=1), _attack(1.025, desk=2))
    edition = Score((Bar(0, 72, 6, 8),), ((0, 0.0), (72, 3.0)), attacks, (Written(1, 8, 20),))
    path = tmp_path / "symphony.musicxml"
    write_musicxml(edition, path)
    assert grade_attacks(edition, reference)["desk100"]["correct"] == 2
    written = grade_musicxml(path, reference)
    assert [written["elapsed_desk_span"][k] for k in ("correct", "predicted", "reference")] == [
        1,
        1,
        2,
    ]


def test_symphony_tie_across_meter_change_matches_one_raw_span(tmp_path):
    perf = tmp_path / "Notes_1_vn_99_Synthetic.txt"
    midi = tmp_path / "Sco_99_Synthetic_vn.mid"
    perf.write_text("1 261.6256 0.5\n")
    _midi(midi, [[(2400, 60, 85), (960, 60, 0)]], change_at=2880)
    reference = load_reference(_manifest([midi, perf], ["vn"]), tmp_path)
    edition = Score(
        (Bar(0, 72, 6, 8), Bar(72, 120, 2, 4)),
        ((0, 0.0), (120, 4.0)),
        (_attack(1.0),),
        (Written(0, 60, 84),),
    )
    path = tmp_path / "tied.musicxml"
    write_musicxml(edition, path)
    report = grade_musicxml(path, reference)
    assert report["nominal_absolute_section_span"]["correct"] == 1
    assert report["nominal_absolute_section_span"]["predicted"] == 1
    assert report["prediction_xml_diagnostics"]["joined_ties"] == 1


def test_silent_declared_part_and_unsupported_score_layout(tmp_path):
    p = tmp_path / "Notes_1_vn_99_Synthetic.txt"
    q = tmp_path / "Notes_2_vn_99_Synthetic.txt"
    midi = tmp_path / "Sco_99_Synthetic_vn_vn.mid"
    p.write_text("1 261.6256 0.5\n")
    q.write_text("")
    _midi(midi, [[(320, 60, 85), (480, 60, 0)], []])
    reference = load_reference(_manifest([midi, q, p], ["vn", "vn"]), tmp_path)
    assert reference.midi.diagnostics["score_midi_layout_supported"] is True
    assert grade_attacks(None, reference)["by_desk"]["S08D02"]["pitch100"]["reference"] == 0
    _midi(midi, [[(320, 60, 85), (480, 60, 0)]])
    reference = load_reference(_manifest([midi, q, p], ["vn", "vn"]), tmp_path)
    assert reference.midi.diagnostics["score_midi_layout_supported"] is False
    assert grade_attacks(reference.attacks, reference)["section100"]["correct"] == 1
    written = grade_musicxml(_xml(tmp_path), reference)
    assert written["written_coverage"]["score_midi_layout_supported"] is False
    assert (
        written["elapsed_section_onset"]["reference"]
        == written["elapsed_section_onset"]["predicted"]
        == 0
    )


def test_midi_without_initial_meter_and_ambiguous_releases(tmp_path):
    path = tmp_path / "rubato.mid"
    _midi(path, [[(0, 60, 60), (60, 60, 70), (97, 60, 0), (40, 60, 0), (100, 74, 80)]], meter=None)
    midi = read_midi(path, (Chair(8),))
    assert len(midi.notes) == 3
    assert midi.measures == () and midi.corroborated_bars == frozenset()
    assert midi.notes[0].duration == Fraction(157, 960)
    assert midi.notes[0].release_ambiguous is True
    assert midi.notes[1].release_ambiguous is True
    assert midi.notes[2].duration is None
    assert midi.diagnostics["off_standard_grid_durations"] == 2
    assert midi.diagnostics["unambiguous_midi_durations"] == 0


def test_work_bootstrap_weights_arrangements_before_works(tmp_path):
    reference = _reference(tmp_path)
    miss = grade_attacks(None, reference)
    hit = grade_attacks(reference.attacks, reference)
    rows = [{"id": "a", "work": "same"}, {"id": "b", "work": "same"}, {"id": "c", "work": "other"}]
    reports = {"a": miss, "b": hit, "c": hit}
    control = dict.fromkeys(reports, miss)
    result = summarize_panel(reports, rows, bootstrap=1000, control=control)
    assert result == summarize_panel(reports, rows, bootstrap=1000, control=control)
    assert result["work_balanced"]["section100"]["mean_f1"] == 0.75
    assert result["pooled"]["section100"]["reference"] == 6
    assert result["pooled"]["section100"]["correct"] == 4
    assert result["paired_work_differences"]["section100"]["mean_f1"] == 0.75
    assert result["work_balanced"]["section100"]["ci95"] == [0.5, 1.0]
    with pytest.raises(ValueError, match="including failures"):
        summarize_panel({"a": miss, "b": hit}, rows)


def test_local_development_reference_audit():
    rows = panels()["dev"]
    if not all(
        (DEVELOPMENT / Path(f["path"]).name).is_file() for row in rows for f in row["files"][1:]
    ):
        pytest.skip("Optional local URMP development archive is incomplete")
    report = development_audit()["recordings"]
    assert set(report) == {row["id"] for row in rows}
    assert sum(r["midi"]["notes"] for r in report.values()) == 5713
    assert sum(r["midi"]["off_standard_grid_durations"] for r in report.values()) == 1596
    assert sum(r["midi"]["off_standard_grid_onsets"] for r in report.values()) == 78
    assert {i for i, r in report.items() if r["midi"]["first_bar_downbeat_corroborated"]} == {
        "17",
        "18",
    }
    for recording in report.values():
        for t in recording["performance_midi_ordered_pitch_agreement"].values():
            v = t["midi_vs_hz_semitone_offset_controls"]
            assert v["0"] == max(v.values())


def test_reject_transposing_xml(tmp_path):
    reference = _reference(tmp_path)
    score = _xml(tmp_path)
    score.write_text(
        score.read_text().replace(
            "</attributes>", "<transpose><chromatic>-2</chromatic></transpose></attributes>"
        )
    )
    with pytest.raises(ValueError, match="concert-pitch"):
        grade_musicxml(score, reference)


@pytest.mark.parametrize("problem", ("program", "channel", "pitch"))
def test_contradicted_midi_mapping_keeps_performance_grade(tmp_path, problem):
    first = tmp_path / "Notes_1_vn_99_Synthetic.txt"
    last = tmp_path / "Notes_2_vc_99_Synthetic.txt"
    path = tmp_path / "Sco_99_Synthetic_vn_vc.mid"
    first.write_text("0 261.6256 0.5\n")
    last.write_text("0 130.8128 0.5\n")
    _midi(path, [[(0, p, 80), (480, p, 0)] for p in (60, 48)])
    midi = mido.MidiFile(path)
    for k, track in enumerate(midi.tracks[1:]):
        for event in track:
            if event.is_meta:
                continue
            if problem == "program" and event.type == "program_change":
                event.program = (42, 40)[k]
            if problem == "channel":
                event.channel = 1 - k
            if problem == "pitch" and event.type == "note_on":
                event.note += 2
    midi.save(path)
    ref = load_reference(_manifest([first, last, path], ["vn", "vc"]), tmp_path)
    assert not ref.midi.diagnostics["score_midi_layout_supported"]
    assert not ref.midi.notes
    assert grade_attacks(ref.attacks, ref)["section100"]["correct"] == 2


def test_mislabeled_suffix_requires_the_exact_pinned_annotation(tmp_path):
    from scripts.chamber_reference import _instrument_tag

    path = tmp_path / "Notes_3_tpt_15_Surprise.txt"
    path.write_text("0 440 .5\n")
    record = next(r for r in panels()["test"] if r["id"] == "15")
    assert _instrument_tag(record, path, "tpt") == "tpt"
    assert _instrument_tag(record, path, "vn") == "vn"
