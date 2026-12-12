"""One-to-one doubling targets and work-isolated operating points."""

import numpy as np
import pytest

from scripts.beating_controls import scene
from scripts.beating_grade import cross_fit, labels, operating_point
from symphony.score import Attack, Chair


def event(t, desk, pitch=60, duration=0.3):
    return Attack(t, t + duration, pitch, Chair(8, desk), 72, 1, 1)


def test_matching_requires_distinct_simultaneous_players_and_pitch():
    notes = np.array(
        [[0, 0.3, 60], [1, 1.3, 60], [2, 2.3, 60], [3, 3.3, 60], [4, 4.3, 60], [5, 5.3, 60]]
    )
    truth = [
        event(0, 1),
        event(0.075, 2),  # exact tolerance
        event(1, 1),
        event(1.076, 2),  # separate entries
        event(2, 1),
        event(2.02, 1),  # one chair
        event(3, 1),
        event(3.05, 2, 72),  # octave
        event(4, 1, duration=0.02),
        event(4.05, 2),  # non-overlapping
    ]
    match, target, edit, total = labels(notes, truth)
    assert total == 1
    assert match.tolist() == [True, True, True, True, True, False]
    assert target.tolist() == edit.tolist() == [True, False, False, False, False, False]


def test_two_detections_on_one_unison_do_not_need_a_third():
    truth = [event(0.02, 1), event(0.06, 2)]
    notes = np.array([[0, 0.2, 60], [0.045, 0.22, 60]])
    hit, target, edit, total = labels(notes, truth)
    assert total == 1
    assert hit.tolist() == target.tolist() == [False, True]
    assert not edit.any()
    _, target, edit, total = labels(notes, truth + [event(0.04, 3)])
    assert total == target.sum() == edit.sum() == 1


def test_unison_never_absorbs_a_transitive_chain():
    notes = np.array([[0.03, 0.22, 60], [0.136, 0.32, 60]])
    hit, target, _, total = labels(notes, [event(0, 1), event(0.06, 2), event(0.13, 3)])
    assert total == 1 and hit.all()
    assert target.tolist() == [True, False]


def test_outer_work_cannot_select_its_own_model_or_threshold():
    work = np.repeat(["a", "b", "c", "d"], 10)
    y = np.tile([0, 1], 20).astype(bool)
    x = np.random.default_rng(692).normal(size=(len(y), 4))
    x[:, 0] += y
    held = work == "c"
    first = cross_fit(x, y, work)
    y[held] = ~y[held]
    second = cross_fit(x, y, work)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a[held], b[held])
    assert operating_point(np.array([1, 0, 1]), np.array([0.8, 0.8, 0.6])) == 0.6


@pytest.mark.parametrize("effect", ["upper_octave", "lower_octave"])
def test_known_and_unknown_octave_controls_have_identical_audio(effect):
    pair, known, gap = scene(290, effect)
    other, unknown, delta = scene(290, "unlisted_" + effect)
    np.testing.assert_array_equal(pair, other)
    np.testing.assert_array_equal(known[:1], unknown)
    assert gap == delta and len(known) == 2 and len(unknown) == 1
    np.testing.assert_allclose(np.sqrt(np.mean(pair**2, axis=1)), 0.1, atol=1e-6)


def test_level_matched_duplicate_is_an_identifiability_limit():
    wave, _, _ = scene(805, "clone")
    np.testing.assert_array_equal(wave[0], wave[1])


def test_sensitivity_hides_all_overlaps_without_losing_candidates():
    from scripts.beating_sensitivity import separate

    notes = np.array(
        [[0.2, 0.9, 60], [0.1, 0.2, 65], [0.0, 0.8, 72], [0.15, 0.85, 60], [0.9, 1.0, 66]]
    )
    groups = separate(notes)
    assert sorted(i for group in groups for i in group) == list(range(len(notes)))
    for group in groups:
        rows = notes[group]
        assert np.all(rows[1:, 0] >= rows[:-1, 1])
