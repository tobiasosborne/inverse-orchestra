"""Small synthetic fixtures. No edition, detector or learned model files required."""

import json
from dataclasses import replace

import numpy as np
import pytest
from lxml import etree

from experiments.conductor import Clock
from experiments.denomination import COUNTS, UNITS, Model, infer, rescale, segments
from scripts.denomination_prepare import sections, simulate
from symphony.score import PPQ, Attack, Bar, Chair, Score, Written


def toy_model():
    k = len(COUNTS)
    weights = np.zeros((k, 13, len(UNITS)))
    weights[:, 1, 1] = 0.8  # more attacks per count -> more mass on quarters
    return Model(
        np.tile([0.01, 0.94, 0.04, 0.01], (k, 1)),
        np.zeros((k, 12)),
        np.ones((k, 12)),
        weights,
        np.full(k, 0.2),
    )


def example(n=3):
    q = np.arange(8 * n + 1, dtype=float)
    t = q / 2
    clock = Clock(t, q, q[::n], ((n, 4),) * 8)
    a = np.arange(0, t[-1], 0.25)
    return clock, np.column_stack((a, a + 0.2, 60 + np.arange(len(a)) % 5))


@pytest.mark.parametrize("n", [2, 3, 6])
def test_denomination_does_not_read_initial_unit_tempo_or_player(n):
    model = toy_model()
    c, heard = example(n)
    answer = infer(c, heard, model=model)
    assert answer.choice == 4 and answer.probabilities[4] > answer.prior[4]
    for d in (1, 2, 4, 8, 16, 32):
        changed = rescale(c, d)
        np.testing.assert_array_equal(changed.beats, c.beats)
        np.testing.assert_array_equal(changed.downbeats, c.downbeats)
        assert infer(changed, heard, model=model) == answer
    wrong = replace(c, times=c.times * 2, source="unrelated", score=10000)
    events = np.column_stack((heard[:, :2] * 2, heard[:, 2], np.arange(len(heard))))
    assert infer(wrong, events[::-1], model=model) == answer
    json.dumps(answer.as_dict(), allow_nan=False)


def test_denomination_discards_pickup_and_respects_signature_changes():
    c, heard = example()
    model = toy_model()
    pickup = Clock(
        np.r_[0, c.times + 0.5],
        np.r_[0, c.quarters + 1],
        np.r_[0, c.bars + 1],
        ((3, 4),) + c.meters,
        pickup=1,
    )
    shifted = np.vstack(([0.1, 0.4, 80], heard + [0.5, 0.5, 0]))
    assert rescale(pickup, 8).pickup == 0.5
    assert infer(pickup, shifted, model=model) == infer(c, heard, model=model)
    mixed = Clock(c.times, c.quarters, c.bars, ((6, 8),) * 4 + ((3, 4),) * 4)
    assert infer(mixed, heard, model=model).choice is None
    runs = list(segments(mixed, heard, model=model))
    assert [(i, j, p.numerator) for i, j, p in runs] == [(0, 4, 6), (4, 8, 3)]
    with pytest.raises(ValueError):
        rescale(mixed, 2)


def test_denomination_uses_only_acoustic_ledger_with_score():
    c, heard = example()
    attacks = tuple(Attack(float(a), float(b), int(p), Chair(1), 65, 1, 1) for a, b, p in heard)
    bars = tuple(Bar(j * 3 * PPQ, (j + 1) * 3 * PPQ, 3, 4) for j in range(8))
    score = Score(bars, ((0, 0.0), (24 * PPQ, 12.0)), attacks, ())
    changed = replace(score, notes=(Written(0, 100, 101),))
    for edition in (score, changed):
        assert infer(edition, model=toy_model()) == infer(c, heard, model=toy_model())


def test_denomination_abstains_when_observations_or_calibration_are_sparse():
    c, heard = example()
    m = toy_model()
    assert infer(c, [], model=m).choice is None
    assert infer(c, heard[:10], model=m).reason == "insufficient observations"
    assert infer(*example(5), model=m).reason == "unsupported numerator"
    m.threshold[:] = 0
    assert set(infer(c, heard, model=m).candidates) == set(UNITS)
    with pytest.raises(ValueError):
        infer(c, [[0, 0, 60]], model=m)
    with pytest.raises(ValueError):
        rescale(c, 3)


def encoded_part(d):
    # Three counts in either quarter or eighth units, including a tie, a chord
    # and a second voice. The two printed versions sound identical.
    unit = 8 // d
    heading = f"""<attributes><divisions>2</divisions>
                <time><beats>3</beats><beat-type>{d}</beat-type></time></attributes>"""

    def note(step, tie="", chord=""):
        return f"""<note>{chord}<pitch><step>{step}</step><octave>4</octave></pitch>
                    <duration>{unit}</duration>{tie}</note>"""

    events = "".join(
        [
            note("C", '<tie type="start"/>'),
            note("E", chord="<chord/>"),
            note("C", '<tie type="stop"/>'),
            note("G"),
            f"<backup><duration>{3 * unit}</duration></backup>",
            note("B"),
        ]
    )
    return etree.fromstring("<part>" + f"<measure>{heading}{events}</measure>" * 8 + "</part>")


def test_two_printed_versions_yield_identical_anonymous_inputs():
    a, b = [next(sections([encoded_part(d)])) for d in (4, 8)]
    assert a[:3] == (3, 4, 8) and b[:3] == (3, 8, 8)
    assert a[3].shape == (32, 3) and [0, 2, 60] in a[3].tolist()
    np.testing.assert_array_equal(a[3], b[3])
    for noisy in (False, True):
        inputs = [simulate(n, count, events, 19, noisy) for n, _, count, events in (a, b)]
        for x, y in zip(*inputs):
            np.testing.assert_array_equal(x, y)
