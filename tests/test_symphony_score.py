from dataclasses import replace

import numpy as np
import pytest

from symphony.score import PPQ, Attack, Bar, Chair, Score, Written, ticks


def example():
    return Score(
        bars=(
            Bar(0, 12, 6, 8),
            Bar(12, 84, 6, 8),
            Bar(84, 180, 2, 2, -1),
            Bar(180, 300, 5, 4, 0, "minor"),
        ),
        clock=((0, 0.42), (12, 0.6), (84, 2.4), (132, 3.8), (300, 8.0)),
        attacks=tuple(
            Attack(0.60, 1.3, 76, c, 71, 0.97, 0.74, 2)
            for c in [Chair(0), Chair(16), Chair(8), Chair(8, 2)]
        ),
        notes=tuple(Written(i, 12, 84) for i in range(4)),
    )


def test_doubled_attack_desk_identity_and_reproducibility(tmp_path):
    score = example()
    assert len(score.ledger()) == 4
    assert {chair.label for chair in score.chairs} == {
        "Flute I",
        "Piccolo I",
        "Violin I",
        "Violin II",
    }
    assert sorted(e.source for e in score.attacks) == [2] * 4
    assert score.bars[0].short and not score.bars[1].short
    assert score.bars[1].meter == (6, 8)
    assert score.locate(84) == (2, 0) and score.locate(83) == (1, 71)
    assert score.time(36) == pytest.approx(1.2)
    assert score.time(score.notes[0].stop) != score.attacks[0].end
    path = tmp_path / "score.json"
    score.save(path)
    assert Score.load(path) == score
    with pytest.raises(FileExistsError):
        score.save(path)
    path.write_text(path.read_text().replace("symphony-1", "symphony-unknown"))
    with pytest.raises(ValueError, match="encoding"):
        Score.load(path)


def test_physical_releases_do_not_rewrite_the_ledger():
    score = example()
    for stop in (0.7, 1.4, 2.9):
        variant = replace(score, attacks=tuple(replace(a, end=stop) for a in score.attacks))
        assert variant.ledger() == score.ledger()
    assert ticks(1 / 3) == PPQ // 3
    with pytest.raises(ValueError):
        ticks(0.17)


def test_reject_ambiguous_or_corrupted_coordinates():
    s = example()
    with pytest.raises(ValueError, match="overlap|Overlapping"):
        replace(
            s,
            attacks=s.attacks + (replace(s.attacks[0], pitch=82),),
            notes=s.notes + (Written(4, 36, 72),),
        )
    with pytest.raises(ValueError, match="Ambiguous"):
        replace(s, attacks=s.attacks + (s.attacks[0],), notes=s.notes + (Written(4, 36, 72, 2),))
    with pytest.raises(ValueError, match="Duplicate"):
        replace(s, notes=s.notes + (s.notes[0],))
    with pytest.raises(ValueError):
        replace(s, clock=((0, 0.5), (300, 0.4)))
    with pytest.raises(ValueError):
        replace(s.bars[1], start=8)
    with pytest.raises(ValueError):
        replace(s.attacks[0], affinity=np.nan)
    with pytest.raises(ValueError):
        replace(s.attacks[0], pitch=70.1)
    with pytest.raises(ValueError):
        Chair(-1)


def test_out_of_bounds_times_are_not_clamped():
    s = example()
    for tick in (-1, 301, float("nan"), [0, 50, 301]):
        with pytest.raises(ValueError, match="Clock query"):
            s.time(tick)
    assert s.time(300) == 8


def test_auditable_wire_format_allows_a_short_ending_and_rejects_interior_holes():
    s = example()
    short = replace(s.bars[-1], stop=288)
    end = replace(s, bars=s.bars[:-1] + (short,), clock=(*s.clock[:-1], (288, 7.8)))
    assert end.bars[-1].short
    with pytest.raises(ValueError, match="excerpt boundary"):
        replace(s, bars=(s.bars[0], replace(s.bars[1], numerator=7), *s.bars[2:]))


def test_release_length_and_onset_error_are_distinct():
    s = example()
    assert not s.validate_evidence(0.001)["outside"]
    # Preserve the wrong original association in the ledger for inspection.
    wrong = replace(s, attacks=(replace(s.attacks[0], start=100, end=101), *s.attacks[1:]))
    assert wrong.alignment()["outside"] == [0]
    with pytest.raises(ValueError, match="evidence"):
        wrong.validate_evidence(0.25)
