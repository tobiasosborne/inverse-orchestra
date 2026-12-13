"""Controls for context, one-use labels and fixed-multiplicity relabeling."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.part_motion.fit import fit, targets
from experiments.part_motion.links import ECHO, GROUPS, LINES, Track, context, features, trace
from experiments.part_motion.predict import ARMS, Model, adjust, assign, decode, predict, slots
from orchestra.parts import NTRAIN


def phrase():
    t = np.r_[0:1.6:0.4, 6:7.6:0.4]
    pitch = np.array([63, 65, 66, 68, 66, 68, 69, 71])
    p = np.full((8, NTRAIN), 0.01)
    p[:, 8] = 0.6
    p[::2, 1] = 0.5
    p[:, 2] = 0.12
    return Track(np.column_stack([t, t + 0.38, pitch]), np.ones(8) * 0.83, p)


def test_transposed_echo_repeats_a_timing_pattern_without_the_query_chord():
    tr = phrase()
    t, _, p = tr.notes.T
    fingerprint = context(t[None, :] - t[:, None], p[None, :] - p[:, None], tr.support)
    np.testing.assert_allclose(fingerprint[:4], fingerprint[4:], atol=2e-6)
    weight = tr.support.copy()
    weight[0] = 0
    before = context(t[None, :] - t[:, None], p[None, :] - p[:, None], weight)
    np.testing.assert_array_equal(before[0], fingerprint[0])
    x = features(tr)
    assert x["echo"][2, 8] > x["echo"][2, 6]
    assert x["previous"][0, 8] == 0 and x["following"][-1, 8] == 0
    assert x["path_both"][1, 8] > 0
    assert (x["same_pitch"] <= x["same_pitch_support"] * 4 + 1e-8).all()


def test_neighbors_are_equivariant_under_reordering_and_time_translation():
    tr = phrase()
    fields = features(tr)
    rng = np.random.default_rng(16)
    ix = rng.permutation(len(tr.notes))
    altered = Track(tr.notes[ix] + np.array([13, 13, 0]), tr.support[ix], tr.scores[ix])
    columns = features(altered)
    for k in LINES + ECHO:
        np.testing.assert_allclose(columns[k], fields[k][ix], rtol=1e-5, atol=2e-6)
    with pytest.raises(ValueError):
        replace(tr, scores=tr.scores * np.nan)
    with pytest.raises(ValueError):
        replace(tr, notes=tr.notes + 0.5)


def test_path_propagates_through_four_successors_only():
    edges = np.eye(7, k=1)
    p = np.ones((7, 1)) * 0.6
    first = trace(edges, p)
    p[5:] = 0.2
    other = trace(edges, p)
    assert first[0] == other[0]
    assert first[1] > other[1]
    assert first[-1] == 0


def test_targets_maximize_hits_without_reusing_a_section_on_unisons():
    tr = phrase()
    ref = np.array([[0, 0.3, 63, 8], [0.01, 0.5, 63, 8], [0.04, 0.3, 63, 1], [0.51, 0.7, 65, 8]])
    y = targets(tr, ref)
    assert y.sum() == 2
    assert y[0, 8] == y[0, 1] == 1
    # The first annotation could use either slot but the second needs the later one.
    pair = Track(np.array([[0, 0.04, 65], [0.09, 0.22, 65]]), tr.support[:2], tr.scores[:2])
    ref = np.array([[0.07, 0.2, 65, 1], [0.18, 0.25, 65, 1]])
    assert targets(pair, ref).sum() == 2


def test_ambiguous_nearby_repetitions_do_not_exchange_desk_labels():
    tr = phrase()
    close = Track(
        np.array([[0.05, 0.08, 65], [0.09, 0.22, 65], [0.3, 0.5, 65]]),
        tr.support[:3],
        tr.scores[:3],
    )
    prior = {(0, 8), (1, 1), (2, 8), (2, 1)}
    high = close.scores.copy()
    high[:, 2] = 0.95
    assert set(assign(close, prior, high)) == {(0, 8), (1, 1), (2, 8), (2, 2)}
    np.testing.assert_array_equal(adjust(tr, np.zeros_like(tr.scores)), tr.scores)


def test_fit_and_checked_decoder_hold_the_inventory_in_the_label_controls():
    track = phrase()
    truth = np.column_stack([track.notes, np.full(8, 1)])
    fit1 = fit([(track, truth)])
    assert set(fit1["models"]) == set(GROUPS)
    source = np.array([[0.7, 0.8, 53, 13, 2, 0.61]])
    original = decode(track, source, track.scores)
    tables = predict(fit1, track, original, track.scores, original)
    assert set(tables) == set(ARMS)
    for name in ("local_labels", "labels"):
        np.testing.assert_array_equal(tables[name][:, [0, 1, 2, 4]], original[:, [0, 1, 2, 4]])
    for out in tables.values():
        np.testing.assert_array_equal(out[out[:, 3] >= NTRAIN], source)
    with pytest.raises(ValueError):
        Model(**(fit1["models"]["local"] | {"columns": ["x"]}))
    with pytest.raises(ValueError):
        slots(track, original[1:])
    wrong = original.copy()
    wrong[0, 0] += 1e-5
    with pytest.raises(ValueError):
        slots(track, wrong)


def test_short_and_silent_context_has_finite_corrections():
    sample = phrase()
    empty = Track(sample.notes[:1], np.zeros(1), np.zeros_like(sample.scores[:1]))
    result = features(empty)
    assert all(not np.any(result[k]) for k in ECHO + LINES)
    assert all(np.isfinite(v).all() for v in result.values())
    assert decode(empty, np.empty((0, 6)), empty.scores).shape == (0, 6)
    assert list(assign(empty, set(), empty.scores)) == []
