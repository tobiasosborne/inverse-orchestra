import numpy as np

from scripts.duet_tempo_check import alternatives


def test_tempo_experiments_leave_existing_evidence_alone():
    scores = np.ones((7, 2, 100), np.float32)
    result = alternatives(scores)
    np.testing.assert_allclose(result["seven_speeds"], scores[3], atol=1e-5)
    assert np.all(result["bar_penalty"][1] < result["bar_penalty"][0])
    assert np.all(scores == 1)
