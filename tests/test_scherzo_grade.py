from scripts.duet_data import dump
from scripts.scherzo_grade import compare
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.transcribe import edition


def test_a_partial_sample_does_not_promote_a_silent_first_desk_or_an_extra_chair(tmp_path):
    attacks = tuple(Attack(0, 0.5, 60, Chair(8, d), 68, 0.7, 0.7) for d in (1, 2, 3))
    notes = tuple(Written(i, 0, 24) for i in range(3))
    trial = Score((Bar(0, 96, 4, 4),), ((0, 0.0), (96, 2.0)), attacks, notes)
    result = edition(trial, tmp_path)
    dump(tmp_path / "attempt.json", result)
    paths = [tmp_path / p for p in ("attempt.json", "concert.musicxml", "ledger.json")]
    reference = {
        "events": [
            {
                "part": "Violin I",
                "bar": 1,
                "pitch": 60,
                "offset": "0",
                "duration": "1",
                "step": "C",
                "alter": 0,
                "octave": 4,
            }
        ],
        "coverage": [{"part": "Violin I", "bar": 1, "meter": [4, 4]}],
    }
    grade = compare(paths, reference)
    assert grade["exact"]["matched"] == grade["exact"]["predicted"] == 1
    assert grade["outside_cells"] == 1 and grade["unmapped_predictions"] == 1
    assert "Trombone I" in grade["missing_parts"]
    reference["events"][0]["part"] = reference["coverage"][0]["part"] = "Trombone I"
    missing = compare(paths, reference)
    assert missing["f1"] == 0 and missing["exact"]["reference"] == 1
    assert missing["outside_cells"] == 2


def test_preserve_failed_reading(tmp_path):
    path = tmp_path / "failed.json"
    dump(path, {"failure": "unsupported meter"})
    assert compare([path], {}) == {"f1": 0.0, "failure": "unsupported meter"}


def test_revision_controls_retain_exact_performance_and_desk(tmp_path):
    from scripts.scherzo_revise import write

    template = Score(
        (Bar(0, 12, 3, 8), Bar(12, 48, 3, 8)),
        ((0, 0.0), (12, 0.5), (48, 2.0)),
        (
            Attack(0.1, 0.3, 60, Chair(10), 70, 0.9, 0.7),
            Attack(0.5, 0.8, 61, Chair(8, 2), 80, 0.6, 0.8),
        ),
        (Written(0, 3, 9), Written(1, 12, 18)),
    )
    source = tmp_path / "original.json"
    template.save(source)
    for choice in ("integrated-base", "shorter-phase", "shorter-lengths", "integrated-joint"):
        out = tmp_path / choice
        key, report = write((source, choice, "sample", out))
        assert key == choice and report["written"] == 2
        updated = Score.load(out / "ledger.json")
        assert updated.clock == template.clock and updated.attacks == template.attacks
