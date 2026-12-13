"""Small chord supports for the separately sealed development ablation."""

import numpy as np
import pytest

from experiments.choir_read.decode import choose, distinct
from experiments.choir_read.model import KEYS
from scripts.choir_read_coverage import CUT, allocate, allocations, grow, rows


def test_monotonic_allocations_include_every_pitch_and_respect_limits():
    for voices in range(9):
        for share in (False, True):
            for d in allocations(voices, share):
                assert d.shape == (4, voices)
                assert np.all(d.any(0)) and np.all(d.sum(0) <= 1 + int(share))
                assert np.all(d.sum(1) <= 2)
                assert np.all(np.diff(np.nonzero(d)[1]) >= 0)
    with pytest.raises(ValueError):
        allocations(9, True)


def test_division_and_optional_unisons_change_only_roles():
    active = np.zeros((KEYS, 120), bool)
    active[[34, 28, 21], 10:60] = True
    active[[40, 36, 32, 28, 24, 20], 60:110] = True
    posterior = np.full((4, KEYS + 1, 120), 0.01)
    posterior[:, 0] = 0.005
    for share in (False, True):
        votes = allocate(active, posterior, share)
        assert np.array_equal(votes.any(0), active)
        assert np.all((votes.sum(1)[:, 81] > 1).sum() == 2)
        assert bool(np.any(votes.sum(0) > 1)) == share
        assert all(start < end for start, end, _, _ in rows(votes))


def test_growth_ablation_preserves_first_support_and_budget():
    z = np.zeros((KEYS, 130), float)
    z[8:32:4, 10:120] = 0.41
    post = np.full((4, KEYS + 1, 130), 0.01)
    original = choose(distinct(z), CUT)
    result = grow(z, original, post)
    assert np.array_equal(result["share"].any(0), original)
    assert np.array_equal(result["divide"].any(0), result["combined"].any(0))
    assert np.max(result["divide"].any(0).sum(0)) == 6
    assert np.max(result["budget4"].sum(0)) == 4
    with pytest.raises(ValueError):
        grow(z, ~original, post)
