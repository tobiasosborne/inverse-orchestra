import numpy as np

from scripts.metre_external_grade import clock_error, estimate, match, reference, tick


def test_musicnet_coordinate_keeps_origin_and_unknown_values(tmp_path):
    ref = tmp_path / "labels.csv"
    ref.write_text(
        "start_time,end_time,instrument,note,start_beat,end_beat,note_value\n"
        "44100,66000,1,60,2,0.5,Quarter\n"
        "66150,90000,41,69,2.3333333333,0.25,Triplet\n"
        "88200,96000,1,62,2.35,0.20,Unknown\n"
        "1764000,1764200,41,80,40,0.125,Thirty Second\n"
    )
    notes, times, beats, audit = reference(ref)
    assert notes == [(0, 60, 48, 24), (1, 69, 56, 8), (0, 62, None, None)]
    assert audit["off_grid"] == audit["unknown_value"] == 1
    assert audit["first_beat"] == 2
    assert len(times) == len(beats) == 3
    assert tick(1.0 / 3) == 8
    assert tick(1.0 / 5) is None
    # Two equal predicted attacks cannot reuse the same label.
    assert match(notes, [notes[0], notes[0]], 3)["correct"] == 1


def test_musicnet_clock_extrapolates_without_reanchoring():
    record = {"times": [0.5, 1.25, 2.25], "quarters": 2}
    positions = [0.125, 0.5, 1.25, 1.75, 2.75]
    np.testing.assert_allclose(clock_error(record, positions, np.zeros(5)), [-1, 0, 2, 3, 5])
    np.testing.assert_allclose(clock_error(record, positions, np.ones(5)), [-2, -1, 1, 2, 4])


def test_musicxml_absolute_onset_across_a_partial_bar(tmp_path):
    path = tmp_path / "pickup.musicxml"
    source = "<score-partwise><part-list>"
    for k, name in enumerate(("Piano", "Violin")):
        source += f'<score-part id="P{k}"><part-name>{name}</part-name></score-part>'
    source += "</part-list>"
    for k in range(2):
        source += f"""
        <part id="P{k}"><measure><attributes><divisions>4</divisions>
          <time><beats>4</beats><beat-type>4</beat-type></time></attributes>
          <note><pitch><step>C</step><octave>4</octave></pitch>
          <duration>4</duration><tie type="start"/></note></measure>
          <measure><note><pitch><step>C</step><octave>4</octave></pitch>
          <duration>4</duration><tie type="stop"/></note>
          <note><pitch><step>D</step><octave>4</octave></pitch><duration>12</duration></note>
        </measure></part>"""
    path.write_text(source + "</score-partwise>")
    assert estimate(path) == [(0, 60, 0, 48), (0, 62, 48, 72), (1, 60, 0, 48), (1, 62, 48, 72)]
