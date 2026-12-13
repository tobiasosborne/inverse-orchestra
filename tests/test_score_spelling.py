"""One ledger binds enharmonic spelling across ties, parts and concert notation."""

import json
from dataclasses import replace
from xml.etree import ElementTree as ET

import pytest

from experiments.provenance import file_sha256
from symphony.engraving import (
    AuditError,
    audit_midi,
    audit_musicxml,
    score_hash,
    write_midi,
    write_musicxml,
)
from symphony.engraving.lily import source
from symphony.engraving.rhythm import Layout
from symphony.expression.plan import source_digest
from symphony.score import Attack, Bar, Chair, Score, Written


def excerpt():
    return Score(
        (Bar(0, 96, 4, 4, 2), Bar(96, 192, 4, 4, -3)),
        ((0, 0.0), (96, 2.0), (192, 4.0)),
        (
            Attack(0.5, 2.4, 61, Chair(2), 81, 0.7, 0.8),
            Attack(2.5, 2.85, 61, Chair(2), 67, 0.7, 0.8),
        ),
        (Written(0, 24, 120), Written(1, 120, 144)),
    )


def test_pitch_names_cross_a_tie_and_survive_transposition(tmp_path):
    a = excerpt()
    b = a.with_spellings([("D", -1, 4), ("C", 1, 4)])
    assert a.ledger() == b.ledger() and a.attacks == b.attacks
    assert score_hash(a) != score_hash(b)
    assert source_digest(b) == score_hash(b)
    b.save(tmp_path / "score.json")
    assert Score.load(tmp_path / "score.json") == b
    assert score_hash(b) == file_sha256(tmp_path / "score.json")
    assert json.loads((tmp_path / "score.json").read_bytes())["format"] == Score.SPELLED_FORMAT
    assert b.with_spellings([None, None]) == a
    audit_midi(b, write_midi(b, tmp_path / "score.mid"))
    for written, expected in [
        (False, [("D", -1), ("D", -1), ("C", 1)]),
        (True, [("E", -1), ("E", -1), ("D", 1)]),
    ]:
        path = write_musicxml(b, tmp_path / f"names-{written}.musicxml", written=written)
        audit_musicxml(b, path, written=written)
        parsed = ET.parse(path)
        got = [
            (p.findtext("step"), int(p.findtext("alter", "0"))) for p in parsed.findall(".//pitch")
        ]
        assert len(got) >= 3 and got[-1] == expected[-1] and set(got[:-1]) == {expected[0]}
        with pytest.raises(AuditError):
            audit_musicxml(a, path, written=written)
    concert = source(Layout(b), title="Example", subtitle="", composer="")
    assert "des'" in concert and "cis'" in concert


def test_bad_names_and_mismatched_labels_fail_closed(tmp_path):
    original = excerpt()
    for bad in [("X", -1, 4), ("D", True, 4), ("B", 3, 4), ("C", 1, 3), ("C", 1, 4.0), ("D", -1)]:
        with pytest.raises(ValueError):
            original.with_spellings([None, bad])
    with pytest.raises(ValueError):
        original.with_spellings([("C", 1, 4)])
    drums = replace(original, attacks=tuple(replace(a, chair=Chair(18)) for a in original.attacks))
    with pytest.raises(ValueError):
        drums.with_spellings([None, ("C", 1, 4)])
    legacy = tmp_path / "legacy.json"
    original.save(legacy)
    obj = json.loads(legacy.read_bytes())
    assert obj["format"] == Score.FORMAT and all("spelling" not in v for v in obj["notes"])
    assert file_sha256(legacy) == source_digest(original)
    obj["notes"][0]["spelling"] = ["C", 1, 4]
    for version in (Score.FORMAT, Score.SPELLED_FORMAT):
        obj["format"] = version
        legacy.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            Score.load(legacy)


def test_unspelled_wire_bytes_match_the_first_exporter(tmp_path):
    """The producing code for this digest was committed at b95fd82."""
    destination = tmp_path / "v1.json"
    score = excerpt()
    score.save(destination)
    expected = "77cad224ec5b1a6ff90b0bd45e1982ae8f86c71de97ce34e12537c75ec1cbc97"
    assert file_sha256(destination) == score_hash(score) == source_digest(score) == expected


@pytest.mark.parametrize(
    ("section", "name"),
    [(2, ("E", -1, 4)), (4, ("A", -1, 4)), (11, ("D", -1, 5)), (16, ("D", -1, 3))],
)
def test_one_name_through_octave_and_diatonic_transpositions(section, name, tmp_path):
    score = excerpt()
    trial = replace(score, attacks=tuple(replace(a, chair=Chair(section)) for a in score.attacks))
    candidate = trial.with_spellings([("D", -1, 4), None])
    file = tmp_path / "score.json"
    candidate.save(file)
    assert Score.load(file) == candidate
    xml = write_musicxml(candidate, tmp_path / "transposed.musicxml", written=True)
    parsed = ET.parse(xml)
    p = parsed.find(".//pitch")
    written = (p.findtext("step"), int(p.findtext("alter", "0")), int(p.findtext("octave")))
    assert written == name
    audit_musicxml(candidate, xml, written=True)
