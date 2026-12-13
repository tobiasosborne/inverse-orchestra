import hashlib
import json
import sys
from copy import deepcopy
from fractions import Fraction

import pytest

from scripts.mahler_reference_grade import score
from scripts.scherzo_print_validate import expected_cells, main, validate


def sample_fixture():
    selection = {"N": 7, "cells": ["A", "B"], "bars": list(range(1, 8))}
    coverage = [
        {"part": part, "bar": bar, "meter": [3, 4]}
        for part, bar in sorted(expected_cells(selection))
    ]
    sample = {
        "coverage": coverage,
        "omissions": [],
        "events": [
            {
                "part": "A",
                "bar": 1,
                "offset": "1/2",
                "duration": "1",
                "pitch": 60,
                "step": "C",
                "alter": 0,
                "octave": 4,
            }
        ],
    }
    return selection, sample


def test_exact_coverage_and_silent_cells():
    selection, sample = sample_fixture()
    assert validate(sample, selection) == {
        "selected": 14,
        "covered": 14,
        "omitted": 0,
        "attacks": 1,
    }
    omitted = sample["coverage"].pop()
    sample["omissions"].append(
        {"part": omitted["part"], "bar": omitted["bar"], "reason": "unreadable"}
    )
    assert validate(sample, selection)["omitted"] == 1


def test_rejects_missing_cells_and_wrong_pitch():
    selection, sample = sample_fixture()
    bad = deepcopy(sample)
    bad["coverage"].pop()
    with pytest.raises(ValueError, match="fully accounted"):
        validate(bad, selection)
    sample["events"][0]["pitch"] = 61
    with pytest.raises(ValueError, match="Pitch and spelling"):
        validate(sample, selection)


def test_rejects_out_of_scope_and_broken_rule():
    selection, sample = sample_fixture()
    sample["events"][0]["part"] = "C"
    with pytest.raises(ValueError, match="outside a covered"):
        validate(sample, selection)
    selection["bars"] = [1, 2]
    with pytest.raises(ValueError, match="predeclared"):
        expected_cells(selection)


def test_cli_binds_sample_to_selection(tmp_path, monkeypatch, capsys):
    selection, sample = sample_fixture()
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    selection_sha = hashlib.sha256(selection_path.read_bytes()).hexdigest()
    sample["source_selection_sha256"] = selection_sha
    sample_path = tmp_path / "sample.json"
    sample_path.write_text(json.dumps(sample))
    sample_sha = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    args = [
        "scherzo_print_validate.py",
        "--sample",
        str(sample_path),
        "--sample-sha256",
        sample_sha,
        "--selection",
        str(selection_path),
        "--selection-sha256",
        selection_sha,
    ]
    monkeypatch.setattr(sys, "argv", args)
    main()
    assert json.loads(capsys.readouterr().out)["covered"] == 14
    sample["source_selection_sha256"] = "0" * 64
    sample_path.write_text(json.dumps(sample))
    args[4] = hashlib.sha256(sample_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="bind"):
        main()


def test_synthetic_sample_consumed_by_historical_grader():
    selection, sample = sample_fixture()
    validate(sample, selection)
    prediction = [
        {
            "part": "A",
            "bar": 1,
            "offset": Fraction(1, 2),
            "duration": Fraction(1),
            "pitch": 60,
            "spelling": ("C", 0, 4),
        }
    ]
    result = score(prediction, {("A", 1): (3, 4)}, sample)
    assert result["exact_written"]["matched"] == 1
    assert result["covered_part_bars"] == 14
