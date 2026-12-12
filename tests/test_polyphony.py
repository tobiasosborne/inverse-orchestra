"""Asset-free checks for view agreement, strict label alignment and desk decisions."""

import hashlib

import numpy as np
import pytest
import soundfile as sf

from experiments.polyphony import Model, Proposals, detect, events, load, propose
from experiments.polyphony.acoustic import near_mono
from experiments.polyphony.detect import join
from experiments.polyphony.match import labels, targets
from experiments.polyphony.pool import clusters
from experiments.sections.views import KEYS
from scripts.polyphony_grade import repeated, subsets


def test_unused_same_view_observations_can_seed_a_second_attack():
    starts = np.array([0.50, 0.54, 0.51, 0.55, 0.548, 0.49, 0.49, 0.56, 0.58])
    pitch = np.array([60, 60, 60, 60, 60, 61, 60, 60, 60])
    view = np.array([0, 0, 1, 1, 2, 0, 1, 3, 3])
    strength = np.array([1.0, 0.92, 0.93, 0.8, 0.62, 0.7, 0.1, 0.4, 0.7])
    rows = clusters(starts, pitch, strength, view)
    # No observation vanishes. No row contains two votes from a channel.
    assert sorted(rows[rows >= 0]) == list(range(len(starts)))
    assert np.array_equal(rows[0, :2], [0, 2])
    assert np.any(np.all(rows[:, :3] == [1, 3, 4], axis=1))
    for row in rows:
        mask = row >= 0
        assert np.array_equal(view[row[mask]], np.flatnonzero(mask))
        assert np.ptp(pitch[row[mask]]) == 0
    assert clusters(starts[:0], pitch[:0], strength[:0], view[:0]).shape == (0, 5)


def test_one_proposal_between_two_references_does_not_invent_a_doubling():
    proposal = np.array([[1.0, 1.4, 67]])
    for second_part in (0, 8):
        notes = np.array([[0.92, 1.0, 67, 8], [1.08, 1.2, 67, second_part]])
        assert labels(proposal, notes).sum() == 1
        assert targets(proposal, notes)[0, 1:].sum() == 1
        neighbors = np.array([[0.91, 1.0, 67], [1.01, 1.3, 67]])
        assert np.array_equal(labels(neighbors, notes).sum(axis=1), [1, 1])


def test_simultaneous_different_desks_can_vote_twice_but_a_duplicate_record_cannot():
    m = np.array([[1.0, 1.5, 67], [1.15, 1.35, 67]])
    ref = np.array(
        [
            [1.0, 1.2, 67, 8],
            [1.0, 1.2, 67, 8],
            [1.0, 1.6, 67, 8],
            [1.0, 1.4, 67, 0],
            [1.16, 1.35, 67, 8],
        ]
    )
    y = labels(m, ref, desks=["first", "first", "second", "flute", "first"])
    assert np.array_equal(y[:, 8], [2, 1])
    assert y[0, 0] == 1 and y.sum() == 4


def offers():
    meta = np.array([[0.50, 0.54, 67], [0.54, 0.75, 67], [0.55, 0.75, 67]])
    scores = np.zeros((3, 12))
    scores[:, 8] = [0.8, 0.85, 0.75]
    scores[1, 0] = 0.6
    dual = np.zeros_like(scores)
    dual[1, 8] = 0.48
    return Proposals(
        meta, np.ones(3), np.zeros((3, 21)), np.ones((3, 5), bool), scores, dual, False
    )


def test_close_reattack_with_a_release_and_independent_desk():
    o = offers()
    env = np.ones(70)
    heard = events(o, env)
    assert [(a.start, a.part, a.chair.desk, a.source) for a in heard] == [
        (0.50, 8, 1, 0),
        (0.54, 0, 1, 1),
        (0.54, 8, 1, 1),
        (0.54, 8, 2, 1),
    ]
    assert len(events(o, env, duplicate=None)) == 3
    assert len(events(o, env, repeats=False)) == 3
    # Without a common observer the two nearby peaks could be time jitter.
    o.present[0] = [1, 0, 0, 0, 0]
    o.present[1:, 0] = False
    assert len(events(o, env)) == 3


def test_timing_shift_cannot_reverse_a_repeat_across_a_seam():
    def piece(onset, corrected):
        return Proposals(
            np.array([[onset, onset + 0.3, 67]]),
            np.ones(1),
            np.ones((1, 21)),
            np.ones((1, 5), bool),
            np.ones((1, 12)),
            np.zeros((1, 12)),
            False,
            np.array([corrected]),
            np.full((1, 12), corrected + 0.3),
        )

    o = join([piece(35.98, 36.025), piece(36.02, 35.975)], False)
    assert o.starts[0] < o.starts[1]
    np.testing.assert_allclose(o.ends - o.starts[:, None], 0.3)


def test_mono_detector_handles_gain_and_independent_channels(tmp_path):
    t = np.arange(16000) / 16000
    a, b = np.sin(2 * np.pi * 440 * t) * 0.4, np.sin(2 * np.pi * 661 * t) * 0.4
    path = tmp_path / "take.wav"
    for x, expected in [
        (a, True),
        (np.column_stack([a, 0.5 * a + 0.001 * b]), True),
        (np.column_stack([a, b]), False),
    ]:
        sf.write(path, x, 16000)
        assert bool(near_mono(path)) == expected


def test_empty_silence_and_audio_binding(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(16000), 16000)
    block = {k: np.empty((0, 12)) for k in KEYS}
    block.update(
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seconds=1.0, env=np.zeros(50)
    )
    empty = Model({}, (), (), {}, tmp_path / "unused.npz")
    offers = propose([block], empty, audio_path=path)
    assert offers.mono and offers.scores.shape == (0, 12)
    assert detect([block], empty, audio_path=path) == ()
    block["sha256"] = "wrong"
    with pytest.raises(ValueError, match="disagree"):
        propose([block], empty, audio_path=path)


def test_wrong_receipt_is_rejected_before_loading_model(tmp_path):
    (tmp_path / "model.json").write_text("{}")
    with pytest.raises(ValueError, match="Digest"):
        load("0" * 64, folder=tmp_path)


def test_rapid_pair_grade_excludes_simultaneous_copies():
    rows = np.array([[1, 1.4, 65, 8], [1, 1.4, 65, 8], [1, 1.25, 65, 0], [1.10, 1.4, 65, 8]])
    copy, pair, rapid = subsets(rows, [1, 2, 1, 1])
    assert len(copy) == len(pair) == len(rapid) == 1
    assert repeated(rapid, rapid) == [1, 1, 1]
    assert repeated(rapid, copy) == [0, 1, 1]
    late = rapid.copy()
    late[:, 1] += 0.06
    assert repeated(rapid, late) == [0, 1, 1]


def test_complete_anonymous_detector_on_both_sides_of_window(tmp_path):
    import torch

    from experiments.library.features import N_BANDS, H
    from experiments.library.learn import compile_bank
    from experiments.polyphony.graph import Listener
    from experiments.sections.context import NAMES

    class NoBias:
        def predict(self, x):
            return np.zeros(len(x))

    # Every label score except violin should be negligible. The fixture
    # supplies model arrays, never labels, and needs no external recording.
    prior = {
        "w1": np.zeros((1, 317, 4)),
        "b1": np.zeros((1, 4)),
        "w2": np.zeros((1, 4, 13)),
        "b2": np.full((1, 13), -8.0),
        "mean": np.zeros(317),
        "scale": np.ones(317),
    }
    prior["b2"][0, [0, 9]] = 8
    net = Listener(417, 135)
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        net.context[-1].bias[1] = -8
    stats = {
        "a": np.zeros(417, np.float32),
        "b": np.ones(417, np.float32),
        "c": np.zeros(135, np.float32),
        "d": np.ones(135, np.float32),
    }
    listener = (stats, [net.eval()])
    bank = tmp_path / "toy.npz"
    shapes = np.zeros((128, 5, 2, len(H)))
    shapes[..., 0] = 1
    compile_bank(
        bank, [("Violin", {}, shapes, np.zeros((128, 5, 2, N_BANDS)), np.zeros((128, 5, 8)))]
    )
    model = Model(prior, listener, listener, {"start": NoBias(), "hold": NoBias()}, bank)
    path = tmp_path / "anonymous.wav"
    t = np.arange(37 * 16000) / 16000
    sf.write(path, 0.12 * np.sin(440 * 2 * np.pi * t), 16000)
    names = (
        *NAMES,
        "string_ensemble",
        "brass_section",
        "voice",
        "piano",
        "acoustic_guitar",
        "synth_strings",
        "harp",
        "piccolo",
        "tuba",
        "church_organ",
    )
    meta = np.zeros((2, 12))
    meta[:, 0] = [35.98, 36.025]
    meta[:, 1] = [36.02, 36.5]
    meta[:, 2] = 69
    meta[:, 4] = 0.9
    d = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "instruments": np.array(names),
        "seconds": 37.0,
        "meta": meta,
        "prob": np.zeros((2, len(names))),
        "shape": np.zeros((2, 24)),
        "hidden": np.zeros((2, 176)),
        "emb": np.zeros((2, 32)),
        "repair": np.ones(2),
        "env": np.ones(1850),
    }
    d["prob"][:, 8] = 1
    candidates = propose([d, d, d], model, audio_path=path)
    assert candidates.mono and candidates.scores.shape == (2, 12)
    assert np.array_equal(candidates.present, [[1, 0, 0, 1, 1]] * 2)
    heard = events(candidates, d["env"])
    assert [a.part for a in heard] == [8, 8]
    np.testing.assert_allclose([a.start for a in heard], meta[:, 0])
