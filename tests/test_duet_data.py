import pytest

from scripts.duet_data import labels, split


def test_all_versions_stay_in_one_group():
    roles = {k: [i for i in range(1, 21) if split(i) == k] for k in ("train", "dev", "test")}
    assert roles["test"] == [4, 5, 9, 10, 14, 15, 19, 20]
    assert [len(v) for v in roles.values()] == [8, 4, 8]
    with pytest.raises(ValueError):
        labels("test")
    with pytest.raises(ValueError):
        split(0)
