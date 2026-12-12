"""Controls for the Beethoven absolute written-score contract."""

from fractions import Fraction
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.beethoven_compare import _legacy_absolute
from scripts.beethoven_grade import BSED, grade_written, load_reference, read_musicxml


def note(step="C", duration=1, *, octave=4, alter="", voice=1, chord=False, tie="", staff=1):
    accidental = f"<alter>{alter}</alter>" if alter != "" else ""
    chord = "<chord/>" if chord else ""
    return (
        f"<note>{chord}<pitch><step>{step}</step>{accidental}<octave>{octave}</octave></pitch>"
        f"<duration>{duration}</duration>{tie}<voice>{voice}</voice><staff>{staff}</staff></note>"
    )


def rest(duration):
    return f"<note><rest/><duration>{duration}</duration></note>"


def bar(label, content, *, meter=None, divisions=2, implicit=False, extra=""):
    attrs = ""
    if meter:
        a, b = meter
        attrs = (
            f"<attributes><divisions>{divisions}</divisions>"
            f"<time><beats>{a}</beats><beat-type>{b}</beat-type></time>{extra}</attributes>"
        )
    implicit = ' implicit="yes"' if implicit else ""
    return f'<measure number="{label}"{implicit}>{attrs}{content}</measure>'


def written(tmp_path, parts, *, part_map=None, filename="score.musicxml", **kwargs):
    roster = "".join(
        f'<score-part id="{i}"><part-name>{name}</part-name></score-part>' for i, name, _ in parts
    )
    body = "".join(f'<part id="{i}">{xml}</part>' for i, _, xml in parts)
    path = tmp_path / filename
    path.write_text(
        f'<score-partwise version="4.0"><part-list>{roster}</part-list>{body}</score-partwise>'
    )
    return read_musicxml(path, part_map, **kwargs)


def test_exact_meter_and_absolute_bar_independent_of_printed_labels(tmp_path):
    original = written(
        tmp_path,
        [("x", "Viola", bar("194a", note(duration=2), meter=(6, 8)) + bar("var.", rest(6)))],
    )
    shifted = written(
        tmp_path, [("x", "Viola", bar("0", rest(6), meter=(6, 8)) + bar("0", note(duration=2)))]
    )
    other_meter = written(
        tmp_path, [("x", "Viola", bar("1", note(duration=2), meter=(3, 4)) + bar("2", rest(6)))]
    )
    renumbered = written(
        tmp_path, [("x", "Viola", bar("0a", note(duration=2), meter=(6, 8)) + bar("0a", rest(6)))]
    )
    report = grade_written(shifted, original)
    assert report["section_local"]["correct"] == 1
    assert report["section_absolute"]["correct"] == 0
    assert grade_written(other_meter, original)["section_local"]["correct"] == 0
    assert grade_written(renumbered, original)["section_absolute"]["correct"] == 1
    assert grade_written(original, original)["bar_grid"]["f1"] == 1


def test_pickup_mid_bar_cut_and_leading_rest(tmp_path):
    pickup = bar("A", note(), meter=(3, 4), implicit=True) + bar("9a", note("D"))
    score = written(tmp_path, [("x", "Flute", pickup)])
    first, second = score.notes
    assert (first.bar, first.position, first.elapsed) == (0, Fraction(5, 2), 0)
    assert (second.bar, second.position, second.elapsed) == (1, 0, Fraction(1, 2))
    cut = bar("5", note(), meter=(3, 4)) + bar("5a", note("D"))
    assert (
        score.notes
        == written(tmp_path, [("x", "Flute", cut)], first_bar_offset=Fraction(5, 2)).notes
    )
    full = written(
        tmp_path, [("x", "Flute", bar("5", rest(5) + note(), meter=(3, 4)) + bar("5a", note("D")))]
    )
    assert full.notes[0].position == Fraction(5, 2)
    assert full.notes[0].elapsed == Fraction(5, 2)
    assert full.measures[1].start == 3
    assert grade_written(full, score)["bar_grid"]["correct"] == 0
    with pytest.raises(ValueError, match="does not fit"):
        written(tmp_path, [("x", "Flute", cut)], first_bar_offset=Fraction(11, 4))
    silent_pickup = bar("A", "", meter=(3, 4), implicit=True) + bar("9a", note("D"))
    shared = written(tmp_path, [("y", "Oboe", silent_pickup), ("x", "Flute", pickup)])
    assert shared.measures == score.measures
    assert shared.notes[0].elapsed == Fraction(1, 2)


def test_chord_backup_forward_and_exact_ties(tmp_path):
    begin = '<tie type="start"/>'
    stop = '<notations><tied type="stop"/></notations>'
    first = rest(3) + note(tie=begin) + note("E", chord=True, tie=begin)
    first += "<backup><duration>4</duration></backup><forward><duration>3</duration></forward>"
    first += note(voice=2)
    second = note(tie=stop) + note("E", chord=True, tie=stop) + note()
    score = written(tmp_path, [("x", "Violin I", bar("m", first, meter=(2, 4)) + bar("n", second))])
    assert score.diagnostics["joined_ties"] == 2
    assert score.diagnostics["unmatched_tie_stops"] == 0
    assert {(n.pitch, n.bar, n.position, n.duration) for n in score.notes} == {
        (60, 0, Fraction(3, 2), 1),
        (64, 0, Fraction(3, 2), 1),
        (60, 0, Fraction(3, 2), Fraction(1, 2)),
        (60, 1, Fraction(1, 2), Fraction(1, 2)),
    }


def test_unison_multiplicity_and_explicit_transposing_desks(tmp_path):
    transpose = "<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>"
    raw = bar("101", note("D", duration=2), meter=(2, 4), extra=transpose)
    concert = bar("0", note(duration=2), meter=(2, 4))
    ref = written(
        tmp_path, [("x", "Clarinet 1", raw), ("y", "Clarinet 2", raw)], concert_pitch=False
    )
    assert {n.pitch for n in ref.notes} == {60}
    one = written(tmp_path, [("z", "Any label", concert)], part_map={"z": (2, 2)})
    report = grade_written(one, ref)
    assert report["section_absolute"]["correct"] == report["desk_absolute"]["correct"] == 1
    assert report["section_absolute"]["reference"] == 2
    wrong = written(tmp_path, [("z", "Any label", concert)], part_map={"z": (2, 3)})
    assert grade_written(wrong, ref)["section_absolute"]["correct"] == 1
    assert grade_written(wrong, ref)["desk_absolute"]["correct"] == 0
    unknown = written(tmp_path, [("z", "Any label", concert)], part_map={"z": (2, None)})
    assert grade_written(unknown, ref)["desk_absolute"]["correct"] == 0
    assert grade_written(unknown, one)["desk_absolute"]["correct"] == 1
    assert written(tmp_path, [("x", "Clarinet 1", raw)]).notes[0].pitch == 62


def test_historical_absolute_gate_uses_same_elapsed_matching():
    row = np.array([[0.5, 0.6, 60, 8, 0.25, 608, 0.125]])
    assert _legacy_absolute(row, row, np.array([4]), np.array([4]))["correct"] == 1
    assert _legacy_absolute(row, row, np.array([4]), np.array([5]))["correct"] == 0


def test_tuplet_exacts_match_across_divisions_and_compressed_xml(tmp_path):
    reference = written(
        tmp_path, [("x", "Flute", bar("1", rest(2) + note(duration=2), divisions=6, meter=(6, 8)))]
    )
    prediction = written(
        tmp_path,
        [("x", "Flute", bar("1", rest(160) + note(duration=160), divisions=480, meter=(6, 8)))],
    )
    assert prediction.notes[0].position == prediction.notes[0].duration == Fraction(1, 3)
    assert grade_written(prediction, reference)["section_absolute"]["correct"] == 1
    path = tmp_path / "score.mxl"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "META-INF/container.xml",
            "<container><rootfiles>"
            '<rootfile full-path="sub/score.musicxml"/></rootfiles></container>',
        )
        archive.write(tmp_path / "score.musicxml", "sub/score.musicxml")
    assert read_musicxml(path).notes == prediction.notes


@pytest.mark.skipif(
    not (BSED / "01_ScoreData/MusicXML_sounding_pitch").exists(),
    reason="Optional local BSED score archive is unavailable",
)
def test_bsed_written_pickup_compound_meter_and_manifest_renumbering():
    pickup = load_reference(3)
    assert len(pickup.notes) == 73
    assert pickup.measures[0].offset == Fraction(23, 8)
    opening = load_reference(11)
    assert len(opening.notes) == 244
    assert opening.measures[0].offset == 0
    assert min(n.elapsed for n in opening.notes) == Fraction(1, 2)
    compound = load_reference(14)
    assert len(compound.notes) == 497
    assert compound.measures[0].label == "194"
    assert all(n.meter == (6, 8) and n.bar < 8 for n in compound.notes)
    assert load_reference(18).measures[0].label == "1"
