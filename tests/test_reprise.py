from dataclasses import replace

import numpy as np
import pytest

from experiments.reprise import discover, similarity
from experiments.reprise.compare import _match, agreement, align
from scripts.reprise import stress, view
from symphony.score import Bar, Chair


def _fixture(order):
    rng = np.random.default_rng(311)
    measures = [
        (Bar(0, 96, 4, 4), [(12 * k, int(v)) for k, v in enumerate(rng.integers(43, 85, 8))])
        for _ in range(32)
    ]
    return view(measures, order, rng)


def test_two_different_lengths_and_no_merging():
    order = [*range(8), *range(8), *range(8, 19), *range(8, 19)]
    score = _fixture(order)
    found = discover(score)
    assert [(p.first, p.other, p.end) for p in found] == [(0, 8, 16), (16, 27, 38)]
    for pair in found:
        assert len(pair.shared_bars) == pair.length
        rows = align(score, pair)
        assert all(len(d["matches"]) == 8 and d["confirmed"] for d in rows)
        report = agreement(score, rows)
        assert report["first_attacks"] == pair.length * 8
        assert report["agreement"]["written"] == 1
    assert len(score.notes) == 38 * 8


def test_constant_ostinato_and_delayed_recapitulation_are_not_adjacent_repeats():
    assert not discover(_fixture([0] * 32))
    assert not discover(_fixture([0, 1, 2, 3] * 8))
    assert not discover(_fixture([*range(8), *range(9, 24), *range(8)]))
    assert not discover(_fixture([0, 1]))
    with pytest.raises(ValueError):
        similarity(_fixture([1]), 0)


def test_no_double_counting_or_identity_information_in_pitch_match():
    a = [(60, 0.2, 0), (60, 0.25, 1), (60, 0.26, 2), (61, 0.2, 3)]
    b = [(60, 0.23, 4), (60, 0.27, 5), (62, 0.25, 6)]
    assert sorted(_match(a, b, 0.05)) == [[1, 4], [2, 5]]
    score = _fixture([*range(8), *range(8)])
    pair = discover(score)[0]
    changed = replace(
        score,
        attacks=tuple(
            replace(a, chair=Chair(9)) if i >= 64 else a for i, a in enumerate(score.attacks)
        ),
    )
    relation = align(changed, pair)
    assert align(score, pair) == relation
    assert agreement(changed, relation)["pairs"] == {
        "pitch": 64,
        "section": 0,
        "chair": 0,
        "written": 0,
    }
    assert pair.report()["first"] == [1, 8]
    with pytest.raises(ValueError):
        align(score, replace(pair, first=-1))


def test_stress_is_seeded_and_has_a_matched_permutation_control():
    score = _fixture(list(range(24)))
    a = stress(score, np.random.default_rng(13), tries=1)
    assert len(a) == 3 and a == stress(score, np.random.default_rng(13), tries=1)
    assert all(r["exact"]["exact"] and not r["shuffled"]["exact"] for r in a)
