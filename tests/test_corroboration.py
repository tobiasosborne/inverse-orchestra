"""One recording can vote at most once on each compatible target attack."""

import itertools
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import logit

from experiments.bridge.sync import Match
from experiments.corroboration import Model, apply, features, fit
from experiments.corroboration.model import SELF, N
from experiments.corroboration.pairs import Partner, exclusive, link
from experiments.corroboration.panel import partners
from experiments.provenance import file_sha256
from experiments.sections.detect import Evidence, events
from orchestra.parts import NTRAIN, PARTS


def test_minimum_lag_matching_matches_exhaustive_search():
    rng = np.random.default_rng(42)
    for _ in range(40):
        x, y = rng.random(4), rng.random(3)
        pairs = list(exclusive(x, y))
        options = [
            (len(v), -sum((x[k] - y[j]) ** 2 for k, j in v))
            for n in range(4)
            for i in itertools.combinations(range(4), n)
            for a in itertools.permutations(range(3), n)
            if all(abs(x[k] - y[j]) <= 0.16 for k, j in zip(i, a, strict=True))
            for v in [tuple(zip(i, a, strict=True))]
        ]
        assert len({k for k, _ in pairs}) == len({j for _, j in pairs}) == len(pairs)
        assert (len(pairs), -sum((x[k] - y[j]) ** 2 for k, j in pairs)) == pytest.approx(
            max(options)
        )
    assert not list(exclusive(np.array([]), y))
    with pytest.raises(ValueError):
        list(exclusive(np.array([np.nan]), y))


def table(t):
    m = np.zeros((len(t), 5))
    m[:, 0] = np.array(t)
    m[:, 1] = m[:, 0] + 0.12
    m[:, 2] = 69
    p = np.zeros((len(t), len(PARTS)))
    p[:, [0, 8]] = 0.28
    q = p[:, :NTRAIN]
    return Evidence(m, np.ones(len(t)), p, q, q, q, q * 0)


def timing(trust=1):
    a = np.linspace(0, 2, 51)
    return Match(a, a, np.full_like(a, trust), 0, True)


def test_lone_vote_on_a_repetition_cannot_confirm_both():
    target = table([0.2, 0.3])
    source = table([0.29])
    other = Partner("B", source, timing())
    assert link(target, other)[0].tolist() == [-1, 0]
    source.meta[:, 2] += 1
    assert link(target, other)[0].tolist() == [-1, -1]
    correction = replace(other, timing=replace(timing(), transpose_right=-1))
    assert link(target, correction)[0].tolist() == [-1, 0]


def model():
    return Model((1.0,) * len(SELF), (2.0,) * N)


def test_unsupported_alignment_and_duplicate_audio_keep_baseline_bit_exact():
    target = table([0.22, 0.73])
    baseline = events(target, np.ones(80), additional=True)
    for partner in (
        Partner("B", target, timing(0)),
        Partner("B", target, replace(timing(), accepted=False)),
        Partner("A", target, timing()),
    ):
        f = features(target, "A", [partner])
        assert not f.weight.any()
        for arm in ("paired", "self", "unchanged"):
            result = apply(target, f, model(), arm)
            np.testing.assert_array_equal(result.boosted, target.scores("joint"))
            assert baseline == events(result, np.ones(80), "boost", additional=True)
    peer = Partner("B", target, timing())
    a = features(target, "A", [peer])
    b = features(target, "A", [peer, peer])
    np.testing.assert_array_equal(a.design, b.design)


def test_minuscule_weight_is_bounded_and_zero_section_evidence_remains_zero():
    target = table([0.1, 0.3, 2.4])
    peer = Partner("B", target, timing(0.001))
    f = features(target, "A", [peer])
    base = target.scores("joint")
    result = apply(target, f, model()).boosted
    assert result[0, 0] > base[0, 0]
    assert logit(result[0, 0]) - logit(base[0, 0]) <= 0.004001
    np.testing.assert_array_equal(result[2], base[2])
    np.testing.assert_array_equal(result[:, 1:8], 0)
    target.meta[0, 0] += 0.01
    with pytest.raises(ValueError, match="order"):
        apply(target, f, model())


def test_calibrated_models_have_checked_columns_and_inputs(tmp_path):
    target = table([0.2, 0.3, 0.6])
    observations = features(target, "A", [Partner("B", table([0.2]), timing())])
    truth = np.zeros_like(observations.base)
    truth[0, 0] = 1
    m = fit([(observations, truth)])
    file = tmp_path / "test.json"
    m.save(file)
    pin = file_sha256(file)
    assert m == Model.load(file, pin)
    assert (
        apply(target, observations, m).boosted[0, 0] > apply(target, observations, m).boosted[2, 0]
    )
    with pytest.raises(ValueError):
        Model((np.nan,) * len(SELF), m.paired)
    with pytest.raises(ValueError):
        Model(m.self_only, m.paired[1:])
    file.write_text(file.read_text().replace("log_odds", "unused"))
    with pytest.raises(ValueError, match="digest"):
        Model.load(file, pin)
    with pytest.raises(ValueError, match="order"):
        Model.load(file, file_sha256(file))


def test_pairings_stay_inside_an_excerpt_and_are_symmetric():
    keys = list("abcdefgh")
    tables = dict.fromkeys(keys, table([0.1]))
    paths = {(a, b): timing() for a, b in itertools.permutations(keys, 2)}
    for i, k in enumerate(keys):
        rows = list(partners(keys, i, tables, paths))
        assert rows[0].key == keys[i ^ 1]
        assert {k, *(p.key for p in rows)} == set(keys[i // 4 * 4 : i // 4 * 4 + 4])
    with pytest.raises(ValueError):
        list(partners(keys[:-1], 0, tables, paths))


def test_all_arms_use_the_identical_detector_on_rejection():
    from scripts.corroboration_predict import ARMS, score

    local = table([0.24, 0.70, 0.97])
    peer = Partner("B", local, replace(timing(), accepted=False))
    result = score(
        local,
        np.ones(100),
        "A",
        [replace(peer, key=k) for k in "BCD"],
        {1: model(), 3: model()},
        peer,
    )
    assert set(result) == set(ARMS)
    for k in ("one", "self", "self_three", "three", "wrong", "copy", "rotated", "displaced"):
        np.testing.assert_array_equal(result["single"], result[k])
    assert len(result["single"]) == 6


def test_grade_counts_surplus_doubling_and_reports_net_matches_only():
    from scripts.corroboration_grade import aggregate, edits, grade
    from scripts.corroboration_predict import ARMS

    ref = np.array([[0.2, 0.6, 69, 8]])
    a = np.array([[0.2, 0.6, 69, 8, 7, 0.9]])
    b = np.vstack([a, [0.25, 0.6, 69, 8, 14, 0.8]])
    one, two = grade(ref, a), grade(ref, b)
    assert two["section100"] == [1, 2, 1]
    two["edits"] = edits(a, b, one, two)
    assert two["edits"] == {"added": 1, "removed": 0, "net_hits": 0}
    one["edits"] = edits(a, a, one, one)
    with pytest.raises(ValueError):
        grade(ref, np.vstack([a, a]))
    row = {name: two if name == "three" else one for name in ARMS}
    with pytest.raises(ValueError):
        aggregate([row] * 3)
    result = aggregate([row] * 8)
    assert result["paired"]["three - single"]["mean"] == pytest.approx(-1 / 3)
    assert result["measures"]["three"]["sections"]["Violin"]["correct"] == 8


def test_movement_desk_reproduction_and_fixed_desk_control(tmp_path):
    from experiments.conductor import Clock
    from scripts.clock_reprint import write
    from scripts.corroboration_movement import assign_native, perform, preserve
    from symphony.placement import place
    from symphony.score import Attack, Chair, Score

    clock = Clock(np.array([0.0, 2.0]), np.array([0.0, 4.0]), np.array([0.0, 4.0]), ((4, 4),))
    attacks = tuple(
        Attack(t, t + 0.42, p, Chair(8), 70, 0.7, 0.6, i)
        for i, (p, t) in enumerate(((70, 0.0), (62, 0.0), (73, 0.5), (64, 0.5)))
    )
    cast = assign_native(attacks, clock)
    assert cast == place(attacks, clock, keep_desks=False, separate_releases=True)[0].attacks
    assert {a.chair.desk for a in cast} == {1, 2}
    assert preserve(cast, attacks) == cast
    alternate = replace(attacks[0], source=88, chair=Chair(8, 3))
    assert preserve(cast, [alternate]) == (alternate,)
    expected, _ = write(cast, clock)
    file = tmp_path / "original.json"
    expected.save(file)
    out = tmp_path / "panel" / "predictions" / "native"
    out.parent.mkdir(parents=True)
    assert perform((out, "native", cast, clock, "test", file))[2] == 4
    assert Score.load(out / "ledger.json") == expected
    assert (out / "concert.musicxml").stat().st_size > 100
