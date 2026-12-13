"""Small score-free fixtures for the four-voice reader."""

import numpy as np
import pytest
import torch

from experiments.choir_read.decode import choose, distinct, event_rows, signals, trace
from experiments.choir_read.infer import dynamics, noteset, same_budget
from experiments.choir_read.model import KEYS, Choir, labels, load, loss, observe, posterior, save
from experiments.choir_read.read import Evidence, restore
from experiments.provenance import file_sha256
from experiments.singing import FRAMES, HOP, PITCH_MIN, SAMPLES
from scripts.choir_read_data import BEDS, SINGERS, VOICES
from scripts.choir_read_forecast import excerpt, performance
from scripts.choir_read_round import target_set


def test_disjoint_work_singer_and_accompaniment_design():
    for table in (BEDS, VOICES, SINGERS):
        a, b, c = (set(table[k]) for k in ("train", "dev", "test"))
        assert a and b and c and not (a & b or b & c or c & a)
    assert all("sym" not in n for names in BEDS.values() for n in names)


def test_partial_supervision_unison_and_rests():
    raw = np.array(
        [[[60.0, 60.0, 0.0], [60.0, -1.0, 0.0], [48.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], np.float32
    )
    ids, active, count = labels(torch.from_numpy(raw))
    truth, valid = target_set(raw)
    assert count.tolist() == [[3, -100, 0]]
    assert valid.tolist() == [[True, False, True]]
    assert ids[0, 1, 1] == -100 and ids[0, 0, 2] == 0
    assert np.array_equal(active.numpy() > 0, truth)
    assert truth[0, :, 0].sum() == 2


def test_harmonic_network_shapes_and_archive(tmp_path):
    with torch.no_grad():
        signal = torch.zeros(1, SAMPLES)
        model = Choir().eval()
        outputs = model(observe(signal))
        unseen = labels(torch.full((1, 4, FRAMES), -1.0))
        assert loss(outputs, unseen) == 0
        roles, keys, counts = posterior(outputs)
        assert tuple(roles.shape) == (1, 4, KEYS + 1, FRAMES)
        assert tuple(keys.shape) == (1, KEYS, FRAMES)
        assert tuple(counts.shape) == (1, 5, FRAMES)
        assert torch.allclose(roles.sum(2), torch.ones_like(roles[:, :, 0]), atol=1e-5)
        path = tmp_path / "weights.npz"
        save(model, path)
        restored = load(path, file_sha256(path))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value)
        with pytest.raises(ValueError):
            load(path, "a" * 64)


def test_register_undo_pitches_and_rests():
    n = 21
    roles = np.zeros((4, KEYS + 1, n))
    roles[:, 1 + 16] = 1
    keys = roles[0, 1:]
    count = np.zeros((5, n))
    count[4] = 1
    e = Evidence(roles, keys, count)
    v = restore(e, -3, n)
    assert np.allclose(v.roles[:, 20], 1, atol=1e-6)
    assert np.allclose(v.keys[19], 1, atol=1e-6)
    assert np.allclose(v.roles.sum(1), 1)
    assert np.array_equal(Evidence.unpack(e.pack()).keys, keys)
    w = restore(e, 17, n)
    assert np.all(w.roles[:, 0] == 1) and not w.keys.any()


def test_four_slot_trace_and_performance_round_trip(tmp_path):
    selected = np.zeros((KEYS, 80), bool)
    for i, k in enumerate((72, 66, 59, 48)):
        selected[k - PITCH_MIN, 5 * i : 70 - i] = True
    role = np.full((4, KEYS + 1, 80), 0.01)
    pitches = trace(selected, role)
    assert np.array_equal(pitches[:, 29], [72, 66, 59, 48])
    assert np.array_equal(noteset(pitches), selected)
    strength = dynamics(np.linspace(-1, 1, 80 * HOP), 80)
    events = event_rows(pitches, selected * 0.9, strength)
    assert np.all(events[:, 1] > events[:, 0])
    assert np.all((events[:, 5:] >= 32) & (events[:, 5:] <= 108))
    performance(events, tmp_path / "voices.mid")
    assert excerpt(pitches, events) == (0.0, 3.2)
    selected[4] = True
    with pytest.raises(ValueError):
        trace(selected, role)


def test_temporal_suppression_and_matched_budget():
    z = np.zeros((KEYS, 30))
    z[12, 3:24] = 0.7
    z[35, 8] = 1.0
    z[22:35, 18:] = 0.6
    filtered = choose(distinct(z), 0.3)
    assert np.all(filtered.sum(0) <= 4)
    assert not filtered[35].any()
    assert filtered[12, 10]
    rival = distinct(z, smooth=False)
    assert same_budget(rival, filtered).sum() == filtered.sum()
    assert not same_budget(np.zeros_like(rival), filtered).any()


def test_no_activity_on_silent_evidence():
    n = 100
    roles = np.zeros((4, KEYS + 1, n), float)
    roles[:, 0] = 1
    count = np.zeros((5, n), float)
    count[0] = 1
    e = Evidence(roles, roles[0, 1:], count)
    for score in signals(e, np.zeros((4, KEYS, n)), e.keys).values():
        assert not score.any()
    blank = trace(np.zeros_like(e.keys, bool), roles)
    assert not blank.any()
    assert event_rows(blank, e.keys, np.zeros(n)).shape == (0, 7)
