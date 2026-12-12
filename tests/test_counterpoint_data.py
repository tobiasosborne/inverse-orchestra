import numpy as np
import pytest

from scripts.counterpoint_data import padding, remaining


def test_challenge_complements_previous_catalogue_without_reading_scores():
    rows = [
        {"ID": str(i), "Composer": "Example", "Catalog No.": "1", "Chords": a, "Clef Change": b}
        for i, (a, b) in enumerate([("No", "No"), ("Yes", "No"), ("No", "Yes"), ("Yes", "Yes")])
    ]
    assert [r["id"] for r in remaining(rows, {"0"})] == ["1", "2", "3"]
    with pytest.raises(ValueError, match="overlap"):
        remaining(rows, {"0", "1"})
    with pytest.raises(ValueError, match="Duplicate"):
        remaining(rows + rows, {"0"})
    with pytest.raises(ValueError, match="Unknown"):
        remaining(rows, {"0", "42"})


def test_padding_requires_an_unexplained_entrance():
    d = {"env": np.ones(50), "repair": np.array([0.0, 0.4]), "meta": np.array([[0.15], [0.4]])}
    assert padding(d)
    d["env"][:20] = 0
    assert not padding(d)
    d["repair"][:] = 0
    assert not padding(d)


def test_missing_edge_or_wrong_digest_rejected():
    from scripts.counterpoint_data import unpack

    main = {
        "env": np.ones(50),
        "repair": np.array([0.4]),
        "meta": np.array([[0.4]]),
        "sha256": "key",
    }
    with pytest.raises(ValueError, match="Wrong audio"):
        unpack(main, "different")
    with pytest.raises(ValueError, match="edge"):
        unpack(main, "key")
    complete = {**main, "edge_meta": np.ones((2, 12))}
    data, edge = unpack(complete, "key")
    assert set(data) == set(main) and edge["meta"].shape == (2, 12)
