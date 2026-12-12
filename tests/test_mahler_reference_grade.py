"""Synthetic cases: no Mahler notation or answer data is included."""

from fractions import Fraction

import pytest

from scripts.mahler_reference_grade import project_reference, read_musicxml, resolve_parts, score


def fixture_xml(first_number="1", bad_tie=False):
    start_length = 1 if bad_tie else 2
    return f'''<score-partwise><part-list><score-part id="P"><part-name>Test</part-name></score-part></part-list>
    <part id="P"><measure number="{first_number}"><attributes><divisions>2</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration></note>
    <note><pitch><step>D</step><octave>4</octave></pitch><duration>{start_length}</duration><tie type="start"/></note>
    </measure><measure number="999"><note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><tie type="stop"/></note>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration></note>
    <backup><duration>4</duration></backup>
    <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice></note>
    <note><chord/><pitch><step>E</step><alter>-1</alter><octave>4</octave></pitch><duration>2</duration><voice>2</voice></note>
    </measure></part></score-partwise>'''


def ref_event(bar, offset, duration, step, octave=4, alter=0):
    pitch = 12 * (octave + 1) + {"C": 0, "D": 2, "E": 4}[step] + alter
    return {
        "part": "section",
        "bar": bar,
        "offset": offset,
        "duration": duration,
        "step": step,
        "alter": alter,
        "octave": octave,
        "pitch": pitch,
    }


def test_parse_ties_chords_ordinal_and_exact_matching(tmp_path):
    f = tmp_path / "prediction.musicxml"
    f.write_text(fixture_xml())
    events, meters = read_musicxml(f, {"Test": "section"})
    assert len(events) == 5
    assert events[1]["duration"] == Fraction(2)
    assert [e["bar"] for e in events] == [1, 1, 2, 2, 2]
    reference = {
        "coverage": [{"part": "section", "bar": x, "meter": [2, 4]} for x in (1, 2)],
        "events": [
            ref_event(1, "0", "1", "C"),
            ref_event(1, "1", "2", "D"),
            ref_event(2, "1", "1", "C"),
            ref_event(2, "0", "1", "C"),
            ref_event(2, "0", "1", "E", alter=-1),
        ],
    }
    result = score(events, meters, reference)
    assert result["exact_written"]["f1"] == 1
    assert result["meter_correct_part_bars"] == 2
    # Same pitch on different voices remains two notes, and wrong meter disqualifies
    # matches while leaving predictions in the false-positive denominator.
    reference["events"].append(ref_event(2, "0", "1", "C"))
    reference["coverage"][1]["meter"] = [3, 4]
    result = score(events, meters, reference)
    assert result["pitch_onset"]["matched"] == 5
    assert result["exact_written"]["matched"] == 2
    assert result["exact_written"]["predicted"] == 5
    assert result["exact_written"]["reference"] == 6
    assert result["by_bar"]["2"]["matched"] == 0


def test_absolute_drift_and_partial_coverage(tmp_path):
    f = tmp_path / "p.xml"
    f.write_text(fixture_xml())
    events, meters = read_musicxml(f, {"Test": "section"})
    ref = {
        "coverage": [{"part": "section", "bar": 1, "meter": [2, 4]}],
        "events": [ref_event(1, "0", "1", "C"), ref_event(1, "1", "2", "D")],
    }
    assert score(events, meters, ref)["exact_written"]["f1"] == 1
    shifted = [dict(e, bar=e["bar"] + 10) for e in events]
    assert score(shifted, meters, ref)["exact_written"]["matched"] == 0
    assert score(shifted, meters, ref)["exact_written"]["predicted"] == 0
    ref["events"].append(ref_event(2, "0", "1", "C"))
    with pytest.raises(ValueError, match="outside covered"):
        score(events, meters, ref)


def test_rejects_noncontiguous_tie_and_mappings(tmp_path):
    f = tmp_path / "p.xml"
    f.write_text(fixture_xml(bad_tie=True))
    # The first voice ends early, but a full-measure second voice establishes
    # that the tie stop does not follow the tie start.
    s = f.read_text().replace(
        '</measure><measure number="999">',
        '<forward><duration>1</duration></forward></measure><measure number="999">',
    )
    f.write_text(s)
    with pytest.raises(ValueError, match="noncontiguous tie"):
        read_musicxml(f, {"Test": "section"})
    with pytest.raises(ValueError, match="part mapping"):
        read_musicxml(f, {"Missing": "section"})


def test_projection_requires_full_cells_and_preserves_doublings():
    coverage = [{"part": x, "bar": 1, "meter": [2, 4]} for x in ("one", "two")]
    note = ref_event(1, "0", "1", "C")
    reference = {"coverage": coverage, "events": [{**note, "part": x} for x in ("one", "two")]}
    merged = project_reference(reference, {"one": "strings", "two": "strings"})
    assert len(merged["coverage"]) == 1
    assert len(merged["events"]) == 2
    event = {
        "part": "strings",
        "bar": 1,
        "offset": Fraction(0),
        "duration": Fraction(1),
        "pitch": 60,
        "spelling": ("C", 0, 4),
    }
    result = score([event], {("strings", 1): (2, 4)}, merged)
    assert result["exact_written"]["matched"] == 1
    assert result["exact_written"]["reference"] == 2
    reference["coverage"].append({"part": "one", "bar": 2, "meter": [2, 4]})
    with pytest.raises(ValueError, match="incomplete section coverage"):
        project_reference(reference, {"one": "strings", "two": "strings"})


def test_explicit_id_mapping_and_duplicate_name_rejection(tmp_path):
    f = tmp_path / "p.xml"
    f.write_text(fixture_xml())
    events, _ = read_musicxml(f, {"P": "section"})
    assert len(events) == 5
    import xml.etree.ElementTree as ET

    root = ET.fromstring(
        '<score-partwise><part-list><score-part id="a"><part-name>Same</part-name></score-part><score-part id="b"><part-name>Same</part-name></score-part></part-list></score-partwise>'
    )
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_parts(root, {"Same": "section"})
    mapped, ignored = resolve_parts(root, {"a": "section"})
    assert mapped == {"a": "section"}
    assert ignored == [{"id": "b", "name": "Same"}]


def test_projection_rejects_event_from_uncovered_source():
    reference = {
        "coverage": [
            {"part": "one", "bar": 1, "meter": [2, 4]},
            {"part": "two", "bar": 1, "meter": [2, 4]},
            {"part": "one", "bar": 2, "meter": [2, 4]},
        ],
        "events": [{**ref_event(2, "0", "1", "C"), "part": "two"}],
    }
    with pytest.raises(ValueError, match="outside covered source cells"):
        project_reference(reference, {"one": "s", "two": "t"})
