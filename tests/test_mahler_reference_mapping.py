"""Chair projection is explicit and does not infer a player's part."""

from scripts.mahler_reference_mapping import section_mapping


def test_concert_chairs_use_exact_sections_and_stable_ids(tmp_path):
    path = tmp_path / "score.musicxml"
    path.write_text("""<score-partwise><part-list>
    <score-part id="S08D01"><part-name>Violin I</part-name></score-part>
    <score-part id="S08D02"><part-name>Violin II</part-name></score-part>
    <score-part id="S11D01"><part-name>Double bass I</part-name></score-part>
    <score-part id="S16D01"><part-name>Piccolo I</part-name></score-part>
    <score-part id="X"><part-name>Violin solo unknown</part-name></score-part>
    </part-list></score-partwise>""")
    result = section_mapping(path, {"v1": "Violin", "v2": "Violin", "bass": "Double bass"})
    assert result["prediction_part_map"] == {
        "S08D01": "Violin",
        "S08D02": "Violin",
        "S11D01": "Double bass",
    }
