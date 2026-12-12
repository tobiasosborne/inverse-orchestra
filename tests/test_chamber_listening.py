import numpy as np
import pytest

from experiments.chamber.listening import align, proposals


def _block(onsets):
    n = len(onsets)
    m = np.zeros((n, 12))
    m[:, 0] = onsets
    m[:, 1] = m[:, 0] + 0.12
    m[:, 2] = 60
    return {
        "sha256": "c" * 64,
        "meta": m,
        "repair": np.ones(n),
        "instruments": np.array(["violin", "oboe"]),
        "prob": np.eye(n, 2),
        "emb": np.eye(n, 4),
        "shape": np.zeros((n, 24)),
        "hidden": np.zeros((n, 176)),
        "env": np.ones(70),
        "beat": np.zeros((2, 70)),
    }


def test_close_pitches_get_distinct_observations():
    d = _block([0.50, 0.54])
    alt = _block([0.548])
    table = proposals([d, alt, _block([])])
    assert table["observed"].tolist() == [[True, False, False], [True, True, False]]
    assert table["stats"][1, 1, 0] == pytest.approx(0.008)
    # Maximizing cardinality must take precedence over a single near-perfect hit.
    x = _block([0.465, 0.506])
    assert align(d["meta"], x["meta"]).tolist() == [0, 1]


def test_repaired_membership_and_anonymous_identity():
    main = _block([0.7, 0.1, 0.4])
    main["repair"][2] = 0
    assert proposals([main])["notes"][:, 0].tolist() == [0.1, 0.7]
    changed = {**main, "sha256": "d" * 64}
    with pytest.raises(ValueError, match="Unrelated"):
        proposals([main, changed])
