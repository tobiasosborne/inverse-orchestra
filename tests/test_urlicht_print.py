import hashlib
import json
from copy import deepcopy
from fractions import Fraction

import pytest

from scripts.urlicht_print import load, validate, verify_sources


def fixture():
    return {
        "format": "urlicht-print/1",
        "complete": True,
        "bars": [
            {"bar": 1, "meter": [4, 4], "length": "1"},
            {"bar": 2, "meter": [3, 4], "length": "3"},
            {"bar": 3, "meter": [4, 4], "length": "4"},
        ],
        "notes": [
            {
                "bar": 1,
                "offset": "0",
                "duration": "2",
                "step": "A",
                "alter": 0,
                "octave": 4,
                "pitch": 69,
            },
            {
                "bar": 3,
                "offset": "0",
                "duration": "4",
                "step": "F",
                "alter": 1,
                "octave": 4,
                "pitch": 66,
            },
        ],
        "rests": [{"bar": 2, "offset": "1", "duration": "2"}],
        "unresolved": [],
    }


def test_coverage_includes_pickup_meter_change_and_cross_bar_tie():
    result = validate(fixture())
    assert result["total_quarters"] == 8
    assert result["bar_starts"] == {1: 0, 2: 1, 3: 4}
    assert [(s["start"], s["end"]) for s in result["spans"]] == [(0, 2), (2, 4), (4, 8)]


def test_gaps_overlap_and_wrong_spelling_rejected():
    sample = fixture()
    sample["rests"][0]["offset"] = "3/2"
    sample["rests"][0]["duration"] = "3/2"
    with pytest.raises(ValueError, match="overlap or uncovered"):
        validate(sample)
    sample = fixture()
    sample["notes"][0]["duration"] = "5/2"
    with pytest.raises(ValueError, match="overlap or uncovered"):
        validate(sample)
    sample = fixture()
    sample["notes"][1]["alter"] = 0
    with pytest.raises(ValueError, match="pitch or spelling"):
        validate(sample)


def test_unknown_span_is_explicit_and_never_reported_complete():
    sample = fixture()
    sample["complete"] = False
    sample["rests"] = []
    sample["unresolved"] = [{"bar": 2, "offset": "1", "duration": "2", "reason": "illegible"}]
    assert validate(sample)["spans"][1]["kind"] == "unresolved"
    sample["complete"] = True
    with pytest.raises(ValueError, match="cannot contain"):
        validate(sample)


def test_incomplete_measure_and_bad_reference_digest_fail(tmp_path):
    sample = fixture()
    bad = deepcopy(sample)
    bad["bars"][1]["length"] = "4"
    with pytest.raises(ValueError, match="physical-bar length"):
        validate(bad)
    path = tmp_path / "reference.json"
    raw = json.dumps(sample).encode()
    path.write_bytes(raw)
    _, result = load(path, hashlib.sha256(raw).hexdigest())
    assert result["total_quarters"] == Fraction(8)
    with pytest.raises(ValueError, match="digest mismatch"):
        load(path, "0" * 64)


def test_source_provenance_requires_all_roles_and_exact_bytes(tmp_path):
    source = tmp_path / "print.bin"
    source.write_bytes(b"synthetic print source")
    sample = fixture()
    sample["provenance"] = {
        "source_sha256": {"primary": hashlib.sha256(source.read_bytes()).hexdigest()}
    }
    verify_sources(sample, {"primary": source})
    with pytest.raises(ValueError, match="Every declared"):
        verify_sources(sample, {})
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Source digest mismatch"):
        verify_sources(sample, {"primary": source})
