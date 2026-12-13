"""Small exactly-solvable attack matching and label-free projection checks."""

from itertools import combinations, product

import numpy as np
import pytest

from experiments.bridge.sync import Match
from experiments.section_headroom.audit import actual, flow_value, interval
from experiments.section_headroom.matching import coincidences, match, neighbors
from experiments.section_headroom.propose import RATE, harmonics, project, select, support
from scripts.section_headroom_checks import caps, spaced


def test_a_pitch_can_serve_another_section_but_not_repeat_a_section():
    ref = np.array([[1.0, 2.0, 60, 0], [1.0, 2.0, 60, 0], [1.0, 2.0, 60, 1]])
    edges = neighbors(ref, np.array([1.0]), np.array([60]))
    sections = ref[:, 3].astype(int)
    valid = np.ones((1, 2), bool)
    assert sum(match(sections, edges, valid) >= 0) == 2
    assert sum(match(sections, edges, valid, [1]) >= 0) == 1
    assert sum(match(sections, edges, valid, [3]) >= 0) == 2
    assert coincidences(ref).tolist() == [3, 3, 2]
    with pytest.raises(ValueError):
        match(sections, edges, valid, initial=[0, 0, -1])


def test_alternate_times_are_one_slot_with_inclusive_tolerance():
    ref = np.array([[0.0, 0.3, 64, 1], [0.2, 0.5, 64, 1], [0.21, 0.5, 63, 1]])
    edges = neighbors(ref, [0.1], [64], alternatives=np.array([[0.0, 0.21, -1.0]]))
    assert edges == [(0,), (0,), ()]
    assert sum(match([1, 1, 1], edges, np.ones((1, 2), bool)) >= 0) == 1
    assert neighbors(ref, [0.100001], [64])[0] == ()


def test_augmentation_reroutes_a_retained_reference_without_losing_it():
    adj = [(0, 1), (0,)]
    valid = np.ones((2, 2), bool)
    # Row zero cannot accept two sections. The earlier label can move.
    solution = match([0, 1], adj, valid, [1, 1], initial=[0, -1])
    assert solution.tolist() == [1, 0]


def enumerate_valid(labels, adj, allow, quota):
    for ids in product(*[[-1, *edges] for edges in adj]):
        pairs = [(i, r) for i, r in zip(ids, labels, strict=True) if i >= 0]
        if len(pairs) != len(set(pairs)) or any(not allow[i, r] for i, r in pairs):
            continue
        if all(ids.count(i) <= limit for i, limit in enumerate(quota)):
            yield np.array(ids) >= 0


def test_subset_bounds_are_tight_even_when_one_other_role_can_compete():
    labels = [0, 1, 0, 2]
    edges = [(0, 1), (1,), (0,), (1,)]
    valid = np.ones((2, 3), bool)
    cap = [1, 2]
    group = np.array([True, False, True, False])
    for limits in (cap, [3, 3]):
        possible = list(enumerate_valid(labels, edges, valid, limits))
        target = max(int(sum(x)) for x in possible)
        counts = [int(sum(group & x)) for x in possible if sum(x) == target]
        actual = caps(labels, edges, valid, limits, group, target)
        assert actual == [min(counts), max(counts)]
        if limits[0] == 3:
            assert actual == interval(labels, edges, valid, group, target)


def test_random_capacitated_matching_agrees_with_independent_max_flow():
    rng = np.random.default_rng(42)
    for _ in range(150):
        n, m, s = rng.integers(1, [14, 10, 6])
        labels = rng.integers(0, s, size=n)
        adj = [tuple(np.flatnonzero(row)) for row in rng.random((n, m)) < 0.44]
        limits = rng.integers(0, s + 1, size=m)
        allowed = rng.random((m, s)) < 0.78
        first = match(labels, adj, allowed & (rng.random((m, s)) < 0.42), limits)
        optimal = match(labels, adj, allowed, limits, first)
        assert np.all(optimal[first >= 0] >= 0)
        assert sum(optimal >= 0) == flow_value(labels, adj, allowed, limits)
        assert len({(i, k) for i, k in zip(optimal, labels, strict=True) if i >= 0}) == sum(
            optimal >= 0
        )


def test_spacing_oracle_matches_exhaustive_subsequence_search():
    rng = np.random.default_rng(10)
    for _ in range(60):
        t = np.sort(rng.uniform(0, 1, 5))
        x = np.sort(rng.uniform(0, 1, 6))
        best = 0
        for n in range(1, 6):
            if any(
                np.all(np.diff(b) >= 0.067) and np.max(abs(np.subtract(a, b))) <= 0.1 + 1e-8
                for a in combinations(t, n)
                for b in combinations(x, n)
            ):
                best = n
        assert spaced(t, x) == best
    assert spaced([0.0, 0.01], [0.0, 0.01]) == 1
    assert spaced([0.0, 0.01], [0.0, 0.067]) == 2
    assert spaced([], []) == 0


def test_replay_rejects_repeated_section_at_the_same_source():
    row = np.array([[1.0, 1.5, 64.0, 2, 0, 0.7]])
    with pytest.raises(ValueError):
        actual(row[:, :3], np.vstack([row, row]))


def test_projection_is_directional_and_requires_absent_local_support():
    timing = Match(np.array([0.0, 5.0, 10.0]), np.array([0.0, 4.0, 8.0]), np.ones(3), 1, True)
    peers = np.array(
        [[2.4, 2.8, 59, 0, 1, 0.72], [2.4, 2.8, 59, 1, 1, 0.5], [3.2, 3.8, 59, 0, 2, 0.5]]
    )
    target = np.array([[3.91, 4.1, 60.0]])
    partners = [(peers, timing), (peers, timing)]
    h = np.zeros((1001, 128))
    extra = project(target, partners, h, 10.0)
    assert extra.shape == (1, 9)
    assert extra[0, :5] == pytest.approx([3.0, 3.5, 60, 0, 2])
    displaced = project(target, partners, h, 10.0, displace=True)
    assert len(displaced) == 2
    assert 8.0 in displaced[:, 0]
    assert not len(
        project(
            target, [(peers, Match(timing.left, timing.right, timing.trust, 1, False))], h, 10.0
        )
    )
    assert {len(x) for x in select(extra, displaced, 100).values()} == {1}
    assert {len(x) for x in select(extra, displaced[:0], 100).values()} == {0}


def test_local_evidence_detects_a_new_harmonic_tone():
    times = np.arange(2 * RATE) / RATE
    samples = np.sin(2 * np.pi * 440 * times) * (times > 1.0)
    features = harmonics(samples.astype(np.float32))
    assert support(features, 1.0, 69) > support(features, 0.5, 69)
    assert support(features, 1.0, 69) > support(features, 1.0, 68)
