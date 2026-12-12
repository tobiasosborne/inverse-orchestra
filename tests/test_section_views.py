import numpy as np

from experiments.sections.views import KEYS, map_back


def test_reverse_pitch_shift_and_disjoint_chunk_ownership():
    m = np.zeros((5, 12))
    m[:, :3] = [[0, 0.5, 62], [1, 1.1, 62], [2, 2.1, 62], [3, 4, 62], [1, 1.3, 21]]
    raw = {k: np.arange(5) for k in KEYS}
    raw["meta"] = m
    first = map_back(raw, 2, 3, 4, 5, 6.35)
    rest = map_back(raw, 2, 3, 5, 7, 6.35)
    assert first["prob"].tolist() == [1]
    assert rest["repair"].tolist() == [2, 3]
    assert rest["meta"][1, 1] == 6.35
    assert np.all(rest["meta"][:, 2] == 60)
    assert raw["meta"][1, 2] == 62
