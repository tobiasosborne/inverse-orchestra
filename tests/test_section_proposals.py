import numpy as np
import pytest

from experiments.sections.detect import Evidence, events, select
from experiments.sections.fit import labels
from experiments.sections.pool import clusters, gather


def test_union_never_joins_an_entire_chain_of_repetitions():
    t = np.array([0.50, 0.54, 0.58, 0.52, 0.54, 0.55])
    pitch = np.array([60, 60, 60, 60, 60, 61])
    view = np.array([0, 1, 1, 1, 0, 1])
    ix = clusters(t, pitch, np.array([1.0, 0.75, 0.7, 0.95, 0.6, 0.85]), view, 2)
    assert np.array_equal(ix, [[0, 3], [-1, 5], [-1, 2]])
    np.testing.assert_array_equal(gather(pitch, ix), [[60, 60], [0, 61], [0, 60]])
    np.testing.assert_array_equal(
        gather(np.column_stack([t, pitch]), ix)[:, :, 1], gather(pitch, ix)
    )


def test_doublings_are_allowed_at_the_same_attack_in_untrained_sections():
    m = np.array([[0.25, 0.70, 77], [0.27, 0.71, 77]])
    prob = np.zeros((2, 21))
    prob[0, [0, 1, 8, 16]] = [0.86, 0.75, 0.9, 0.93]
    prob[1, [1, 2]] = [0.81, 0.72]
    single = prob[:, :12]
    copies = np.zeros_like(single)
    copies[0, 8] = 0.6
    e = Evidence(m, np.ones(2), prob, single, single, single, copies)
    notes = events(e, np.ones(50), additional=True, duplicate=0.5)
    assert [(a.part, a.chair.desk) for a in notes] == [
        (0, 1),
        (8, 1),
        (8, 2),
        (16, 1),
        (1, 1),
        (2, 1),
    ]
    assert len({n.source for n in notes}) == 2
    assert {n.pitch for n in notes} == {77}
    untrained = events(e, np.ones(50))
    assert {a.part for a in untrained} == {0, 1, 2, 8}


def test_section_labels_allow_different_parts_and_repeated_desks():
    m = np.array([[1.0, 2.0, 65, 0.0, 0.7], [1.5, 2.0, 65, 0.0, 0.7]])
    truth = np.array(
        [
            [1.0, 1.4, 65, 8],
            [0.99, 1.3, 65, 8],
            [1.01, 2.0, 65, 1],
            [1.48, 2.0, 65, 1],
            [0.58, 2.0, 65, 3],
        ]
    )
    y = labels(m, truth)
    assert y[0, 8] == 2 and y[0, 1] == 1 and y[1, 1] == 1 and y.sum() == 4


def test_threshold_and_playable_ranges():
    m = np.array([[0.0, 0.3, 42], [0.5, 0.9, 67]])
    scores = np.ones((2, 2))
    assert list(select(m, scores, 0.5)) == [(1, 0), (1, 1)]
    with pytest.raises(ValueError):
        list(select(m, scores, np.nan))


def test_high_voice_affinity_cannot_cancel_all_the_other_sections(monkeypatch):
    from experiments.sections import detect as listening
    from orchestra.evidence import Event

    monkeypatch.setattr(listening, "posteriors", lambda d, w: (None, None))
    proposals = [Event(0.2, 0.8, 67, 12, 0.85, 1.05), Event(0.2, 1.8, 55, 10, 0.88, 0.79)]
    monkeypatch.setattr(listening, "decode_events", lambda *args: proposals)
    result = listening.original({"meta": np.zeros((2, 12)), "env": np.ones(100)}, {})
    assert [(e.part, e.affinity) for e in result] == [(12, 1.0), (10, 0.79)]
