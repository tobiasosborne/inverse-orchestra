"""Original synthetic notes only: verify desk identity, timing, and refusals."""

from pathlib import Path

import pytest

from scripts.classical_grade import check_review, compare, inspect_xml


def note(step="C", duration=1, tie=""):
    mark = f'<tie type="{tie}"/>' if tie else ""
    return f"<note><pitch><step>{step}</step><octave>4</octave></pitch><duration>{duration}</duration>{mark}</note>"


def rest(duration=1):
    return f"<note><rest/><duration>{duration}</duration></note>"


def score(parts, *, beats=2, beat_type=4, repeat=False, transpose=False):
    listing = "".join(
        f'<score-part id="{part}"><part-name>{part}</part-name></score-part>' for part in parts
    )
    trans = "<transpose><chromatic>-2</chromatic></transpose>" if transpose else ""
    music = ""
    for name, measures in parts.items():
        music += f'<part id="{name}">'
        for i, contents in enumerate(measures):
            attrs = (
                (
                    f"<attributes><divisions>1</divisions><time><beats>{beats}</beats>"
                    f"<beat-type>{beat_type}</beat-type></time>{trans}</attributes>"
                )
                if i == 0
                else ""
            )
            ending = (
                '<barline><repeat direction="backward"/></barline>' if repeat and i == 0 else ""
            )
            music += f'<measure number="{i + 1}">{attrs}{contents}{ending}</measure>'
        music += "</part>"
    return f"<score-partwise><part-list>{listing}</part-list>{music}</score-partwise>"


def write(path, content):
    Path(path).write_text(content)
    return path


def test_exact_desk_swap_and_projection_do_not_invent_doublings(tmp_path):
    ref = write(tmp_path / "r.xml", score({"a": [note("C") + rest()], "b": [note("E") + rest()]}))
    swapped = write(
        tmp_path / "p.xml", score({"x": [note("E") + rest()], "y": [note("C") + rest()]})
    )
    r = inspect_xml(ref, {"a": "Violin I", "b": "Violin II"})
    p = inspect_xml(swapped, {"x": "Violin I", "y": "Violin II"})
    result = compare(r, p, {"Violin I": "Violin", "Violin II": "Violin"})
    assert result["part_identity"]["total"]["matched"] == 0
    assert result["section"]["total"]["f1"] == 1
    assert result["bar_grid"]["f1"] == 1

    unisons = write(
        tmp_path / "u.xml", score({"a": [note("C") + rest()], "b": [note("C") + rest()]})
    )
    missing = write(tmp_path / "m.xml", score({"x": [note("C") + rest()], "y": [rest(2)]}))
    result = compare(
        inspect_xml(unisons, {"a": "Violin I", "b": "Violin II"}),
        inspect_xml(missing, {"x": "Violin I", "y": "Violin II"}),
        {"Violin I": "Violin", "Violin II": "Violin"},
    )
    assert result["section"]["total"]["matched"] == 1
    assert result["section"]["total"]["reference"] == 2
    assert result["section"]["total"]["f1"] == pytest.approx(2 / 3)


def test_meter_pickup_and_absolute_bar_drift_are_strict(tmp_path):
    ref = write(tmp_path / "r.xml", score({"a": [note("C") + rest(), note("E") + rest()]}))
    wrong_meter = write(
        tmp_path / "meter.xml",
        score({"a": [note("C") + rest(), note("E") + rest()]}, beats=4, beat_type=8),
    )
    shifted = write(tmp_path / "shift.xml", score({"a": [rest(2), note("C") + rest()]}))
    r = inspect_xml(ref, {"a": "Solo"})
    p = inspect_xml(wrong_meter, {"a": "Solo"})
    assert compare(r, p, {"Solo": "Solo"})["part_identity"]["total"]["matched"] == 0
    assert compare(r, p, {"Solo": "Solo"})["bar_grid"]["matched"] == 0
    p = inspect_xml(shifted, {"a": "Solo"})
    assert compare(r, p, {"Solo": "Solo"})["part_identity"]["total"]["matched"] == 0
    pickup = write(tmp_path / "pickup.xml", score({"a": [note("C"), note("E") + rest()]}))
    p = inspect_xml(pickup, {"a": "Solo"})
    assert compare(r, p, {"Solo": "Solo"})["part_identity"]["total"]["matched"] == 1


def test_tie_join_and_unsupported_score_features_fail_closed(tmp_path):
    tied = write(
        tmp_path / "tie.xml",
        score({"a": [rest() + note("C", tie="start"), note("C", tie="stop") + rest()]}),
    )
    parsed = inspect_xml(tied, {"a": "Solo"})
    assert len(parsed["notes"]) == 1
    assert parsed["notes"][0]["duration"] == 2
    repeated = write(tmp_path / "repeat.xml", score({"a": [note("C") + rest()]}, repeat=True))
    with pytest.raises(ValueError, match="Repeats"):
        inspect_xml(repeated, {"a": "Solo"})
    transposed = write(
        tmp_path / "transpose.xml", score({"a": [note("C") + rest()]}, transpose=True)
    )
    with pytest.raises(ValueError, match="transposing"):
        inspect_xml(transposed, {"a": "Solo"})
    with pytest.raises(ValueError, match="mapping"):
        inspect_xml(tied, {})


def test_reference_review_cannot_be_implicit():
    with pytest.raises(ValueError, match="review"):
        check_review({}, "a" * 64)
    review = {
        "format": "classical-reference-review/1",
        "reference_sha256": "a" * 64,
        "comparison_mode": "literal-written",
        "checks": {
            k: True
            for k in (
                "concert_pitch",
                "printed_score_checked",
                "absolute_bars_checked",
                "repeat_traversal_checked",
                "part_identities_checked",
            )
        },
        "notes": "Original synthetic fixture only.",
    }
    check_review(review, "a" * 64)
    review["checks"]["part_identities_checked"] = False
    with pytest.raises(ValueError, match="incomplete"):
        check_review(review, "a" * 64)


def test_grade_cli_requires_first_prediction_seal_before_reference_access(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys

    from scripts import classical_grade
    from scripts.classical_gate import freeze, record_write, seal

    root = tmp_path
    for folder in ("src", "runs/classical/input", "runs/classical/private", "outputs/classical"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    (root / "src/model.py").write_text("pass\n")
    audio = root / "runs/classical/input/audio.wav"
    plan = {
        "inputs": ["src/model.py"],
        "variants": {"primary": "outputs/classical/primary"},
        "settings": {
            "information_budget": "audio-only",
            "device": "cpu",
            "workers": 1,
            "primary_variant": "primary",
            "revision": "synthetic-fixture",
        },
    }
    frozen = freeze(root, plan, "runs/classical/model.json")
    audio.write_bytes(b"fixture")
    variant = root / "outputs/classical/primary"
    variant.mkdir()
    contents = score({"P": [note("C") + rest()]})
    files = {
        "concert.musicxml": contents.encode(),
        "ledger.json": b"{}",
        "score.mid": b"fixture",
        "notes.csv": b"fixture",
    }
    for name, body in files.items():
        (variant / name).write_bytes(body)
    hashes = {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}
    (variant / "attempt.json").write_text(
        json.dumps(
            {
                "digests": hashes,
                "chair_map": {"P": {"section": 8, "desk": 1}},
                "audio": hashlib.sha256(audio.read_bytes()).hexdigest(),
                "method": "primary",
            }
        )
    )
    monkeypatch.chdir(root)
    accessed = []
    original_inspect = classical_grade.inspect_xml
    monkeypatch.setattr(classical_grade, "inspect_xml", lambda *args: accessed.append(args))
    args = [
        "classical_grade",
        "--seal",
        "runs/classical/seal.json",
        "--seal-sha256",
        "0" * 64,
        "--prediction",
        "outputs/classical/primary/concert.musicxml",
        "--prediction-sha256",
        hashes["concert.musicxml"],
        "--reference",
        "runs/classical/private/reference/ref.xml",
        "--reference-sha256",
        "0" * 64,
        "--mapping",
        "runs/classical/private/reference/map.json",
        "--mapping-sha256",
        "0" * 64,
        "--review",
        "runs/classical/private/reference/review.json",
        "--review-sha256",
        "0" * 64,
        "--output",
        "outputs/classical/result.json",
    ]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(FileNotFoundError):
        classical_grade.main()
    assert accessed == []
    wave_sha = hashlib.sha256(audio.read_bytes()).hexdigest()
    source = root / "runs/classical/private/source.json"
    source.write_text("synthetic source")
    raw_source = root / "runs/classical/private/audio-source.mp3"
    raw_source.write_bytes(b"synthetic raw")
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    receipt_sha = record_write(
        root / "runs/classical/private/acquisition.json",
        {
            "format": "classical-acquisition/1",
            "source_manifest_path": "runs/classical/private/source.json",
            "source_manifest_sha256": source_sha,
            "original_sha256": hashlib.sha256(raw_source.read_bytes()).hexdigest(),
            "model_freeze_sha256": frozen,
            "anonymous_audio_sha256": wave_sha,
        },
    )
    sealed = seal(
        root,
        "runs/classical/model.json",
        frozen,
        "runs/classical/input/audio.wav",
        wave_sha,
        "runs/classical/seal.json",
        acquisition_path="runs/classical/private/acquisition.json",
        acquisition_digest=receipt_sha,
        source_digest=source_sha,
    )
    reference_dir = root / "runs/classical/private/reference"
    reference_dir.mkdir()
    ref = reference_dir / "ref.xml"
    ref.write_text(contents)
    raw, printed = reference_dir / "raw.krn", reference_dir / "print.pdf"
    raw.write_bytes(b"fake synthetic source")
    printed.write_bytes(b"fake synthetic print")
    file_hash = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    mapping = reference_dir / "map.json"
    mapping.write_text(
        json.dumps(
            {
                "reference_parts": {"P": "S08D01"},
                "prediction_parts": {"P": "S08D01"},
                "sections": {"S08D01": "Violin"},
            }
        )
    )
    review = reference_dir / "review.json"
    review.write_text(
        json.dumps(
            {
                "format": "classical-reference-review/1",
                "reference_sha256": file_hash(ref),
                "mapping_sha256": file_hash(mapping),
                "comparison_mode": "literal-written",
                "checks": {
                    k: True
                    for k in (
                        "concert_pitch",
                        "printed_score_checked",
                        "absolute_bars_checked",
                        "repeat_traversal_checked",
                        "part_identities_checked",
                    )
                },
                "notes": "Synthetic sources independently specified by test.",
                "source_digests": {
                    "runs/classical/private/reference/raw.krn": file_hash(raw),
                    "runs/classical/private/reference/print.pdf": file_hash(printed),
                },
            }
        )
    )
    for flag, val in [
        ("--seal-sha256", sealed),
        ("--reference-sha256", file_hash(ref)),
        ("--mapping-sha256", file_hash(mapping)),
        ("--review-sha256", file_hash(review)),
    ]:
        args[args.index(flag) + 1] = val
    monkeypatch.setattr(classical_grade, "inspect_xml", original_inspect)
    classical_grade.main()
    result = json.loads((root / "outputs/classical/result.json").read_text())
    assert result["part_identity"]["total"]["f1"] == 1
    assert result["section"]["total"]["f1"] == 1


def test_extra_bars_and_wrong_pitch_spelling_are_counted(tmp_path):
    sharp = "<note><pitch><step>C</step><alter>1</alter><octave>4</octave></pitch><duration>1</duration></note>"
    flat = "<note><pitch><step>D</step><alter>-1</alter><octave>4</octave></pitch><duration>1</duration></note>"
    ref = write(tmp_path / "r.xml", score({"a": [sharp + rest()]}))
    pred = write(tmp_path / "p.xml", score({"a": [flat + rest(), note("E") + rest()]}))
    result = compare(
        inspect_xml(ref, {"a": "Solo"}), inspect_xml(pred, {"a": "Solo"}), {"Solo": "Solo"}
    )
    assert result["part_identity"]["total"]["matched"] == 0
    assert result["part_identity"]["total"]["predicted"] == 2
    assert result["bar_grid"]["predicted"] == 2
    assert result["bar_grid"]["matched"] == 1


def test_grace_and_unpitched_events_are_counted_as_exclusions(tmp_path):
    grace = "<note><grace/><pitch><step>D</step><octave>4</octave></pitch></note>"
    percussion = "<note><unpitched><display-step>C</display-step><display-octave>4</display-octave></unpitched><duration>1</duration></note>"
    path = write(tmp_path / "excluded.xml", score({"a": [grace + note("C") + percussion]}))
    parsed = inspect_xml(path, {"a": "Solo"})
    assert parsed["grace_notes_excluded"] == 1
    assert parsed["unpitched_notes_excluded"] == 1
    assert len(parsed["notes"]) == 1


def test_key_signature_agreement_is_reported_separately(tmp_path):
    base = score({"a": [note("C") + rest()]})
    ref = write(
        tmp_path / "ref.xml",
        base.replace(
            "<divisions>1</divisions>",
            "<divisions>1</divisions><key><fifths>1</fifths><mode>major</mode></key>",
        ),
    )
    pred = write(
        tmp_path / "pred.xml",
        base.replace(
            "<divisions>1</divisions>",
            "<divisions>1</divisions><key><fifths>0</fifths><mode>major</mode></key>",
        ),
    )
    result = compare(
        inspect_xml(ref, {"a": "Solo"}), inspect_xml(pred, {"a": "Solo"}), {"Solo": "Solo"}
    )
    assert result["part_identity"]["total"]["f1"] == 1
    assert result["key_signature_grid"]["matched"] == 0
    assert result["key_signature_grid"]["reference"] == 1
