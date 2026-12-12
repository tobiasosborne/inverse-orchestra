import numpy as np

from experiments.duet.events import clusters, grouped
from experiments.duet.fusion import decode
from scripts.duet_fit import targets
from scripts.duet_metrics import evaluate, pair, unisons


def test_nearby_proposals_support_two_voices_but_not_two_hits_per_player():
    a = np.array([[0.2, 0.5, 62, 0.94], [0.8, 1.0, 62, 0.9]])
    b = np.array([[0.21, 0.65, 62, 0.89]])
    t, p, ix = clusters([a, b])
    assert len(t) == 2 and ix.tolist() == [[0, 0], [1, -1]]
    candidates = np.column_stack([t, t + 0.1, p])
    ref = np.array([[0.2, 0.55, 62, 0], [0.21, 0.72, 62, 1], [0.83, 0.9, 62, 1]])
    result = targets(candidates, ref)
    assert result[:, :, 0].tolist() == [[1, 0], [1, 1]]
    assert len(unisons(ref)) == 1
    assert len(pair(ref, candidates, player=False)) == 2
    assert evaluate(ref, ref[[0, 2]])["unisons"] == {"correct": 0, "reference": 1}
    assert evaluate(ref, ref)["unisons"]["correct"] == 1


def test_independent_player_thresholds_and_midi_ranges():
    events = np.array([[0.01, 0.31, 65], [1.0, 2.0, 45]])
    values = np.array([[0.80, 0.70, -0.025, 0.4], [0.88, 0.75, 0, 0.2]])
    result = decode(events, [values, values])
    assert result.shape == (3, 4) and result[:, 0].min() == 0
    assert list(result[:, 3]) == [0, 1, 0]
    assert list(grouped({"base": np.array([[0, 0.5, 67, 0], [0, 0.5, 67, 40]])})[:, 3]) == [0, 1]


def test_maximum_matching_prefers_eligible_notes():
    a = np.array([[0.0, 0.20, 70, 0], [0.09, 0.45, 70, 0]])
    b = np.array([[0.07, 0.20, 70, 0], [0.16, 0.45, 70, 0]])
    assert len(pair(a, b)) == 2
    assert len(pair(a, b, tol=0.05)) == 1
    assert len(pair(a, b, tol=0.05, release=True)) == 0
    assert evaluate(a, [])["player"]["f1"] == 0
