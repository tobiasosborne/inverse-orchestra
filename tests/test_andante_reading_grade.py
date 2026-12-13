"""Small score fixtures for the post-seal movement reader."""

import json

import pytest

from experiments.provenance import file_sha256
from scripts.andante_reading_grade import assess, identities, submission
from symphony.score import Chair


def test_solo_field_does_not_swallow_unreviewed_desks():
    chairs = [Chair(0, 1), Chair(0, 3), Chair(8, 1), Chair(8, 2), Chair(10, 1), Chair(10, 2)]
    mapping = {"Violin I": "Violin", "Violin II": "Violin", "Cello": "Cello", "Flute I": "Flute"}
    literal, grouped = identities(chairs, mapping)
    assert literal == {
        "S00D01": "Flute I",
        "S08D01": "Violin I",
        "S08D02": "Violin II",
        "S10D01": "Cello",
    }
    assert grouped["S10D02"] == "Cello" and grouped["S00D03"] == "Flute"


def test_failed_attempt_is_preserved_instead_of_rescoring_an_alternative(tmp_path):
    p = tmp_path / "predictions" / "original" / "attempt.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"audio": "first", "method": "original", "failure": "missing clock"}))
    rows = submission(tmp_path, "original", "first", {str(p): file_sha256(p)})
    assert assess(("original", rows))[1] == {"desk_f1": 0.0, "failure": "missing clock"}
    with pytest.raises(ValueError, match="Wrong audio"):
        submission(tmp_path, "original", "second", {str(p): file_sha256(p)})
    with pytest.raises(ValueError, match="Missing"):
        submission(tmp_path, "shortcut", "first", {})


def test_self_reported_xml_must_also_be_in_the_signed_output(tmp_path):
    p = tmp_path / "predictions" / "original" / "attempt.json"
    p.parent.mkdir(parents=True)
    p.write_text(
        json.dumps(
            {
                "audio": "first",
                "method": "original",
                "digests": {"concert.musicxml": "a", "ledger.json": "b"},
            }
        )
    )
    with pytest.raises(ValueError, match="Unsealed"):
        submission(
            tmp_path,
            "original",
            "first",
            {str(p): file_sha256(p), str(p.parent / "concert.musicxml"): "a"},
        )
