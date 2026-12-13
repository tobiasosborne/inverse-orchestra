"""Clock bias is estimated from observations without moving a bar of the delivered score."""

from dataclasses import replace
from itertools import pairwise, product

import numpy as np
import pytest

from experiments.bridge.sync import Match
from experiments.phase_grid import estimate, revise, transported
from experiments.phase_grid.timing import Phases, best_path
from experiments.subdivision import revise as fixed
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Score
from tests.test_subdivision import conflicting, values


def delayed(delay, *, count=3):
    score, expected = conflicting((3, 8), figures=(count,), jitter=0.005)
    return replace(
        score,
        attacks=tuple(replace(a, start=a.start + delay, end=a.end + delay) for a in score.attacks),
    ), expected


@pytest.mark.parametrize("delay", [-0.075, 0.075])
@pytest.mark.parametrize("count", [2, 3, 4])
def test_shared_lag_recovers_delayed_runs_without_moving_an_attack(delay, count, tmp_path):
    source, expected = delayed(delay, count=count)
    result, status = revise(source)
    assert (
        source.bars == result.bars
        and source.clock == result.clock
        and source.attacks == result.attacks
    )
    assert values(result) == expected
    result.validate_evidence(0.135)
    if count == 3:
        assert values(fixed(source)[0]) != expected
        assert np.median(status["lag_seconds"]) == pytest.approx(delay, abs=0.015)
        audit_midi(result, write_midi(result, tmp_path / "clock.mid"))
        audit_musicxml(result, write_musicxml(result, tmp_path / "clock.musicxml"))


def test_minimum_lag_path_and_no_support():
    rng = np.random.default_rng(92)
    c = rng.random((4, 3))
    shift = rng.random((3, 3))
    path = best_path(c, shift)

    def cost(ids):
        return c[np.arange(4), list(ids)].sum() + sum(shift[i, j] for i, j in pairwise(ids))

    assert cost(path) == pytest.approx(min(map(cost, product(range(3), repeat=4))))
    score, _ = delayed(0.05)
    assert np.all(estimate(score, use_attacks=False).lags == 0)
    with pytest.raises(ValueError):
        estimate(score, tempo_smoothing=-1)
    with pytest.raises(ValueError):
        Phases(np.array([1.0, 0.0]), np.zeros(2)).times(score)


def test_transported_phase_ignores_whole_beats_and_abstains_outside_path():
    score, _ = delayed(0)
    a = np.linspace(0, 20, 60)
    match = Match(a, a, np.ones_like(a), 0, True)
    p = estimate(score)
    shift, w = transported(score, score, match, p.centers, np.full(len(p.centers), 12))
    np.testing.assert_allclose(shift, 0.0, atol=1.0e-10)
    assert w.min() == 1
    peer = (score, replace(match, accepted=False))
    assert np.all(estimate(score, peer=peer).lags == p.lags)
    empty = Score(score.bars, score.clock, (), ())
    assert revise(empty)[0] == empty


def test_every_phase_control_preserves_source_notes_and_auditable_time():
    from scripts.andante_phase import READINGS, correction
    from scripts.subdivision_predict import fixed as verify_inventory

    source, _ = delayed(0.047)
    seconds = np.linspace(0, 20, 60)
    match = Match(seconds, seconds, np.ones_like(seconds), 0, True)
    for _, action in READINGS.values():
        reading, _ = correction(source, action, (source, match))
        verify_inventory(source, reading)
        reading.validate_evidence(0.135)
    with pytest.raises(ValueError):
        correction(source, "partner")


@pytest.mark.parametrize("clip", [1, 6, 12, 17, 24, 27])
def test_pickup_omits_empty_leading_cells_and_preserves_a_partial_beat(clip):
    from experiments.subdivision.rhythm import pulses
    from symphony.score import Bar

    total = clip + 36
    score = Score((Bar(0, clip, 3, 8), Bar(clip, total, 3, 8)), ((0, 0.0), (total, 3.0)), (), ())
    cells = list(pulses(score))
    assert cells[0].start == 0 and cells[-1].end == total
    assert all(c.start < c.end <= c.unit + c.width for c in cells)
    assert all(left.end == right.start for left, right in pairwise(cells))
    assert cells[0].unit == (clip - 1) % 12 - 11
    assert len(cells) == (clip + 11) // 12 + 3
    assert revise(score)[0] == score
