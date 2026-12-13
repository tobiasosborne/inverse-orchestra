"""No recordings, labels or fitted parameters are needed for these clock checks."""

import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.metre_rank import Model, rank, select
from experiments.metre_rank.fit import Example, crossfit
from experiments.metre_rank.hypotheses import Proposal, generate
from experiments.metre_rank.pauses import pause_edits, repair
from experiments.metre_rank.phrases import motifs
from experiments.metre_rank.pulse import Pulse
from scripts.metre_rank_scale import ensemble
from symphony.chamber import write_attacks
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Attack, Chair


def test_rank_stable_grouping_and_exports(tmp_path):
    d, notes = ensemble(0.3, 4)
    attacks = tuple(
        Attack(float(t), float(e), int(p), Chair(0, int(k) + 1), 68, 0.99, 0.90)
        for t, e, p, k in notes
    )
    result = rank(d, attacks, limit=3)
    best = result[0]
    assert best.clock.meters == ((4, 4),) * 8
    assert best.confidence is None and best.confidence_interval is None
    assert best.clock.score == pytest.approx(sum(best.terms.values()))
    assert best.margin == pytest.approx(best.clock.score - result[1].clock.score)
    assert all(r.margin < 0 for r in result[1:])
    json.dumps([r.as_dict() for r in result], allow_nan=False)
    score, _ = write_attacks(attacks, best.clock)
    assert score.attacks == attacks
    audit_musicxml(score, write_musicxml(score, tmp_path / "read.musicxml"))
    audit_midi(score, write_midi(score, tmp_path / "read.mid"))


def test_anonymous_ranking_and_unit_rivals():
    d, notes = ensemble(0.3, 4)
    pool = generate(d, notes)
    selected = select(pool, limit=1)[0].clock
    other = notes.copy()
    other[:, 3] = 100 - other[:, 3]
    altered = rank({**d, "track_title": "ignored", "nominal_meter": (3, 2)}, other[::-1], limit=1)
    np.testing.assert_allclose(altered[0].clock.times, selected.times)
    assert selected.meters == altered[0].clock.meters
    # Preserve both signatures even when all written quarter coordinates agree.
    common = next(
        a
        for a in pool.proposals
        if a.meter == (4, 4)
        and a.first == 0
        and a.rate == 1
        and np.median(np.diff(a.pulse.times)) < 0.9
    )
    cut = next(
        a
        for a in pool.proposals
        if a.meter == (2, 2) and a.first == 0 and a.pulse is common.pulse and a.rate == common.rate
    )
    np.testing.assert_allclose(common.clock().downbeats, cut.clock().downbeats)
    assert len(cut.clock().beats) * 2 == len(common.clock().beats)
    assert any(a.first == 3.5 and a.meter == (4, 4) for a in pool.proposals)


def test_opening_rest_preserves_following_beat_times():
    pulse = Pulse(np.arange(13) * 0.5 + 2, "test", 1.0)
    full = Proposal(pulse, 1, 0, 0, (4, 4), 3).clock()
    rest = Proposal(pulse, 1, 3.5, 3.5, (4, 4), 4).clock()
    assert rest.pickup == 0 and rest.position(2) == 3.5
    np.testing.assert_allclose(full.times[:12], rest.time(np.arange(12) + 3.5))
    np.testing.assert_allclose(np.diff(rest.bars), 4)
    assert np.all(np.diff(rest.times) > 0)


def test_repeated_contours_recover_one_pause_count():
    # A melody returns a perfect fifth higher, after a one-count overrun.
    t = np.r_[np.arange(12), np.arange(12) + 17]
    pitch = np.arange(12) ** 2 % 23 + 50
    notes = np.column_stack([t, t + 0.75, np.r_[pitch, pitch + 7], np.zeros(len(t))])
    clock = Clock(np.arange(33.0), np.arange(33.0), np.arange(0, 33, 4.0), ((4, 4),) * 8)
    pairs = motifs(notes)
    edits = pause_edits(clock, notes, pairs)
    assert len(edits) == 1 and edits[0].change == -1
    revised = repair(clock, edits)
    np.testing.assert_array_equal(revised.position(t), np.r_[t[:12], t[12:] - 1])
    assert np.all(np.diff(revised.times) > 0)
    assert not pause_edits(clock, notes, pairs[:5])
    assert repair(clock, ()) is clock


def test_training_omits_every_take_of_the_work_and_calibrates_by_rank():
    def example(group):
        x = np.column_stack([np.linspace(0, 1, 5), np.zeros(5)])
        return Example(group, x, np.arange(5) / 4, np.arange(5) == 4, np.arange(5))

    rows = [example(j) for j in (0, 0, 1, 2, 3)]
    before = crossfit(("one", "two"), rows)[0]
    changed = [
        replace(r, x=-r.x, target=r.target[::-1], success=~r.success) if r.work == 0 else r
        for r in rows
    ]
    after = crossfit(("one", "two"), changed)[0]
    np.testing.assert_array_equal(before.weights, after.weights)
    np.testing.assert_array_equal(before.calibration, after.calibration)
    assert before.calibration[0, 0] == 1
    assert 0 < before.calibration[1, 2] < 1


def test_invalid_observations_and_parameters():
    with pytest.raises(ValueError):
        rank({"beat": np.zeros((2, 200))}, [(0, 0.2, np.nan)])
    with pytest.raises(ValueError):
        rank({"beat": np.zeros((2, 200))}, [])
    with pytest.raises(ValueError):
        Model(("first",), np.array([np.nan]))


def test_rank_confidence_is_a_stored_frequency_and_margin_remains_separate(tmp_path):
    from experiments.metre_rank import VERSION

    d, notes = ensemble(0.3, 4)
    pool = generate(d, notes)
    model = tmp_path / "toy.npz"
    calibration = np.array([[0.6, 0.4, 0.8], [0.2, 0.0, 0.4]])
    np.savez(
        model,
        format=VERSION,
        features=pool.features,
        weights=np.ones(len(pool.features)),
        calibration=calibration,
    )
    ranks = select(pool, model=model, limit=3)
    assert [r.confidence for r in ranks] == [0.6, 0.2, None]
    assert ranks[0].confidence_interval == (0.4, 0.8)
    assert ranks[0].margin > 0
    assert ranks[0].margin == pytest.approx(select(pool, model=model, limit=1)[0].margin)
    with pytest.raises(ValueError):
        select(pool, model=Model(("wrong",), np.ones(1)))
    with pytest.raises(ValueError):
        rank(d, notes, limit=-1)


def test_seed_metadata_cannot_change_a_prediction():
    d, notes = ensemble(0.3, 4)
    seed = Clock(np.arange(33.0) / 2, np.arange(33.0), np.arange(0, 33, 4.0), ((4, 4),) * 8)
    first = rank(d, notes, seed=seed, limit=1)[0]
    second = rank(d, notes, seed=replace(seed, score=1e6, source="other"), limit=1)[0]
    assert first.as_dict() == second.as_dict()
