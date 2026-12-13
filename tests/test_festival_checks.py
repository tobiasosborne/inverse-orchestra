import numpy as np
import pytest

from scripts.festival_checks import joint, pitch_offset, roles, simple_roles


def test_highest_first_and_independent_register_controls():
    track = np.zeros((4, 4, 128), bool)
    track[3, 0, 45] = True
    track[0, 1, 71] = True
    track[1, 2, 63] = True
    track[2, 2, 56] = True
    track[0, 3, 69] = track[3, 3, 50] = True
    musical = track.any(0)
    np.testing.assert_array_equal(simple_roles(musical, nearest=True), track)
    high = simple_roles(musical, nearest=False)
    assert joint(high, track)["matches"] == 2
    assert np.array_equal(high.any(0), musical)
    check = roles(track, track, track, track)
    assert check["permutations_at_least_as_high"] == 1
    assert check["permuted_mean"] == pytest.approx(0.25)
    assert check["measured"]["pitch_set_f1"] == 1


def test_divisi_capacity_is_different_from_the_distinct_pitch_limit():
    reference = np.zeros((4, 1, 128), bool)
    reference[0, 0, 67:69] = True
    reference[1, 0, 67] = True
    reference[3, 0, 50] = True
    estimate = simple_roles(reference.any(0), nearest=True)
    stats = roles(estimate, estimate, reference, reference)
    assert stats["missing_from_four_pitch_cap"] == 0
    assert stats["missing_from_role_capacity"] == [1, 0, 0, 0]
    assert stats["lost_to_unison_pooling"] == 1
    assert stats["written_pitches"]["pitch_set_f1"] == 1
    assert stats["written"]["pitch_set_f1"] < 1
    crowded = reference.any(0)
    crowded[0, 30:35] = True
    with pytest.raises(ValueError):
        simple_roles(crowded, nearest=False)


def test_pitch_offsets_never_wrap():
    notes = np.zeros((3, 128), bool)
    notes[:, 0] = notes[:, 127] = True
    assert np.array_equal(np.where(pitch_offset(notes, 1))[1], [1, 1, 1])
    assert np.array_equal(np.where(pitch_offset(notes, -1))[1], [126, 126, 126])
    with pytest.raises(ValueError):
        pitch_offset(notes, 0)
