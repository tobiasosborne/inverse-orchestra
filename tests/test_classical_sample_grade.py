"""Synthetic partial-cell grading: boundaries, doublings and honest coverage."""

import copy

import pytest

from scripts.classical_grade import inspect_xml
from scripts.classical_sample_grade import compare, verify_sample


def note(step):
    return (
        f"<note><pitch><step>{step}</step><octave>4</octave></pitch><duration>1</duration></note>"
    )


def rest():
    return "<note><rest/><duration>1</duration></note>"


def fixture(parts):
    listing = "".join(
        f'<score-part id="{i}"><part-name>{i}</part-name></score-part>' for i in parts
    )
    body = "".join(
        f'<part id="{i}"><measure number="1"><attributes><divisions>1</divisions><time><beats>2</beats><beat-type>4</beat-type></time></attributes>{event}{rest()}</measure></part>'
        for i, event in parts.items()
    )
    return f"<score-partwise><part-list>{listing}</part-list>{body}</score-partwise>"


def sample():
    return {
        "format": "classical-score-sample/1",
        "total_bars": 1,
        "source_parts": ["I", "II"],
        "coverage": [{"part": p, "bar": 1, "meter": [2, 4], "length": "2"} for p in ("I", "II")],
        "events": [
            {
                "part": "I",
                "bar": 1,
                "offset": "0",
                "duration": "1",
                "pitch": 60,
                "step": "C",
                "alter": 0,
                "octave": 4,
            },
            {
                "part": "II",
                "bar": 1,
                "offset": "0",
                "duration": "1",
                "pitch": 64,
                "step": "E",
                "alter": 0,
                "octave": 4,
            },
        ],
    }


def test_scope_part_swaps_and_extra_instrument_are_reported(tmp_path):
    path = tmp_path / "prediction.xml"
    path.write_text(fixture({"a": note("E"), "b": note("C"), "c": note("G")}))
    mapping = {"a": "I", "b": "II", "c": "Voice"}
    prediction = inspect_xml(path, mapping)
    prediction["meters_part_labels"] = set(mapping.values())
    result = compare(sample(), prediction, {"I": "Violin", "II": "Violin", "Voice": "Voice"})
    assert result["part_identity"]["total"]["matched"] == 0
    assert result["section"]["total"]["f1"] == 1
    assert result["predictions_inside_coverage"] == 2
    assert result["predictions_outside_coverage"] == 1


def test_unison_multiplicity_and_incomplete_groups_fail_closed(tmp_path):
    reference = sample()
    reference["events"][1] = copy.deepcopy(reference["events"][0])
    reference["events"][1]["part"] = "II"
    path = tmp_path / "prediction.xml"
    path.write_text(fixture({"a": note("C"), "b": rest()}))
    mapping = {"a": "I", "b": "II"}
    prediction = inspect_xml(path, mapping)
    prediction["meters_part_labels"] = set(mapping.values())
    result = compare(reference, prediction, {"I": "Violin", "II": "Violin"})
    assert result["section"]["total"]["reference"] == 2
    assert result["section"]["total"]["predicted"] == 1
    assert result["section"]["total"]["f1"] == pytest.approx(2 / 3)
    reference["coverage"].pop()
    reference["events"].pop()
    with pytest.raises(ValueError, match="incomplete source-part coverage"):
        compare(reference, prediction, {"I": "Violin", "II": "Violin"})


def test_sample_invalid_pitch_or_outside_scope_is_rejected():
    reference = sample()
    reference["events"][0]["pitch"] = 61
    with pytest.raises(ValueError, match="pitch and spelling"):
        verify_sample(reference)
    reference = sample()
    reference["events"][0]["bar"] = 2
    with pytest.raises(ValueError, match="outside"):
        verify_sample(reference)


def test_merged_reference_staff_can_grade_all_predicted_desks_by_section(tmp_path):
    reference = {
        "format": "classical-score-sample/1",
        "total_bars": 1,
        "source_parts": ["combined"],
        "coverage": [{"part": "combined", "bar": 1, "meter": [2, 4], "length": "2"}],
        "events": [
            {
                "part": "combined",
                "bar": 1,
                "offset": "0",
                "duration": "1",
                "pitch": 60,
                "step": "C",
                "alter": 0,
                "octave": 4,
            },
            {
                "part": "combined",
                "bar": 1,
                "offset": "0",
                "duration": "1",
                "pitch": 64,
                "step": "E",
                "alter": 0,
                "octave": 4,
            },
        ],
    }
    path = tmp_path / "prediction.xml"
    path.write_text(fixture({"a": note("C"), "b": note("E")}))
    mapping = {"a": "I", "b": "II"}
    prediction = inspect_xml(path, mapping)
    prediction["meters_part_labels"] = set(mapping.values())
    result = compare(reference, prediction, {"combined": "Violin", "I": "Violin", "II": "Violin"})
    assert result["part_identity"]["total"]["predicted"] == 0
    assert result["section"]["total"]["predicted"] == 2
    assert result["section"]["total"]["f1"] == 1
    assert result["predictions_outside_coverage"] == 2
    assert result["section_predictions_outside_coverage"] == 0


def test_conflicting_reference_meter_cells_are_rejected():
    reference = sample()
    reference["coverage"][1]["meter"] = [4, 8]
    with pytest.raises(ValueError, match="bar grid"):
        verify_sample(reference)


def test_partial_cli_checks_seal_sources_and_review_mode(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys

    from scripts import classical_sample_grade
    from scripts.classical_gate import freeze, record_write, seal

    root = tmp_path
    for folder in ("src", "runs/classical/input", "runs/classical/private", "outputs/classical"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "src/model.py").write_text("pass\n")
    plan = {
        "inputs": ["src/model.py"],
        "variants": {"primary": "outputs/classical/primary"},
        "settings": {
            "information_budget": "audio-only",
            "device": "cpu",
            "workers": 1,
            "primary_variant": "primary",
            "revision": "synthetic",
        },
    }
    frozen = freeze(root, plan, "runs/classical/freeze.json")
    audio = root / "runs/classical/input/audio.wav"
    audio.write_bytes(b"fixture")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    private = root / "runs/classical/private"
    source = private / "source.json"
    source.write_text("fixture")
    raw = private / "audio-source.mp3"
    raw.write_bytes(b"fixture raw")
    receipt = record_write(
        private / "acquisition.json",
        {
            "format": "classical-acquisition/1",
            "source_manifest_path": "runs/classical/private/source.json",
            "source_manifest_sha256": sha(source),
            "original_sha256": sha(raw),
            "model_freeze_sha256": frozen,
            "anonymous_audio_sha256": sha(audio),
        },
    )
    variant = root / "outputs/classical/primary"
    variant.mkdir()
    (variant / "concert.musicxml").write_text(fixture({"a": note("C"), "b": note("E")}))
    for name in ("ledger.json", "score.mid", "notes.csv"):
        (variant / name).write_bytes(b"fixture")
    digests = {
        name: sha(variant / name)
        for name in ("concert.musicxml", "ledger.json", "score.mid", "notes.csv")
    }
    (variant / "attempt.json").write_text(
        json.dumps(
            {
                "audio": sha(audio),
                "method": "primary",
                "digests": digests,
                "chair_map": {"a": {"section": 8, "desk": 1}, "b": {"section": 8, "desk": 2}},
            }
        )
    )
    sealed = seal(
        root,
        "runs/classical/freeze.json",
        frozen,
        "runs/classical/input/audio.wav",
        sha(audio),
        "runs/classical/seal.json",
        acquisition_path="runs/classical/private/acquisition.json",
        acquisition_digest=receipt,
        source_digest=sha(source),
    )
    directory = private / "reference"
    directory.mkdir()
    reference = directory / "sample.json"
    ref = sample()
    ref["source_parts"] = ["S08D01", "S08D02"]
    for row in [*ref["coverage"], *ref["events"]]:
        row["part"] = {"I": "S08D01", "II": "S08D02"}[row["part"]]
    reference.write_text(json.dumps(ref))
    printed = directory / "print.pdf"
    printed.write_bytes(b"fixture print")
    mapping = directory / "mapping.json"
    mapping.write_text(
        json.dumps(
            {
                "prediction_parts": {"a": "S08D01", "b": "S08D02"},
                "sections": {"S08D01": "Violin", "S08D02": "Violin"},
            }
        )
    )
    checks = {
        k: True
        for k in (
            "concert_pitch",
            "printed_score_checked",
            "absolute_bars_checked",
            "repeat_traversal_checked",
            "part_identities_checked",
            "complete_cells_checked",
        )
    }
    review = directory / "review.json"
    review.write_text(
        json.dumps(
            {
                "format": "classical-sample-review/1",
                "sample_sha256": sha(reference),
                "mapping_sha256": sha(mapping),
                "comparison_mode": "performance-unrolled",
                "checks": checks,
                "notes": "Synthetic review.",
                "source_digests": {"runs/classical/private/reference/print.pdf": sha(printed)},
            }
        )
    )
    args = [
        "classical_sample_grade",
        "--seal",
        "runs/classical/seal.json",
        "--seal-sha256",
        sealed,
        "--prediction",
        "outputs/classical/primary/concert.musicxml",
        "--prediction-sha256",
        digests["concert.musicxml"],
        "--sample",
        "runs/classical/private/reference/sample.json",
        "--sample-sha256",
        sha(reference),
        "--mapping",
        "runs/classical/private/reference/mapping.json",
        "--mapping-sha256",
        sha(mapping),
        "--review",
        "runs/classical/private/reference/review.json",
        "--review-sha256",
        sha(review),
        "--output",
        "outputs/classical/sample-result.json",
    ]
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="comparison mode differ"):
        classical_sample_grade.main()
    assert not (root / "outputs/classical/sample-result.json").exists()
    args.extend(["--comparison-mode", "performance-unrolled"])
    classical_sample_grade.main()
    result = json.loads((root / "outputs/classical/sample-result.json").read_text())
    assert result["section"]["total"]["f1"] == 1
    assert result["primary_protocol"] is False


def test_protocol_requires_every_window_and_an_explanation_per_omission():
    from scripts.classical_sample_grade import expected_bars

    ref = sample()
    ref["total_bars"] = 106
    with pytest.raises(ValueError, match="coverage"):
        verify_sample(ref)
    windows = expected_bars(106)
    assert len(windows) == 24 and {1, 2, 3, 104, 105, 106} <= windows
    ref["omissions"] = [
        {"part": name, "bar": bar, "reason": "illegible"}
        for name in ref["source_parts"]
        for bar in sorted(windows - {1})
    ]
    verify_sample(ref)
    ref["omissions"][0]["reason"] = ""
    with pytest.raises(ValueError, match="omission"):
        verify_sample(ref)
    assert expected_bars(4) == {1, 2, 3, 4}


def test_identity_cannot_be_permuted_after_grading():
    from scripts.classical_grade import verify_mapping
    from symphony.score import Chair

    roster = {"a": Chair(8, 1), "b": Chair(8, 2)}
    mapping = {
        "prediction_parts": {"a": "S08D01", "b": "S08D02"},
        "sections": {"S08D01": "Violin", "S08D02": "Violin"},
    }
    review = {"mapping_sha256": "a" * 64}
    verify_mapping(roster, mapping, review, "a" * 64)
    with pytest.raises(ValueError, match="rename"):
        verify_mapping(
            roster,
            {**mapping, "prediction_parts": {"a": "S08D02", "b": "S08D01"}},
            review,
            "a" * 64,
        )
    with pytest.raises(ValueError, match="section"):
        verify_mapping(
            roster,
            {**mapping, "sections": {"S08D01": "Viola", "S08D02": "Violin"}},
            review,
            "a" * 64,
        )
