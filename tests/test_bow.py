import numpy as np
import torch

from experiments.bow.analysis import RATE, extract
from experiments.bow.network import Envelope, inputs, losses, predict, samples
from experiments.bow.play import Performer
from scripts.bow_train import motion


def fixture():
    t = np.arange(RATE * 2) / RATE
    phase = 2 * np.pi * np.cumsum(440 * 2 ** (0.01 * np.sin(2 * np.pi * 6 * t))) / RATE
    x = 0.2 * np.sin(phase) + 0.1 * np.sin(2 * phase)
    notes = np.array([[0.2, 0.93, 69, 1], [1.1, 1.8, 69, 1]])
    return extract(x, notes)


def test_control_bank_excludes_waveforms_and_reproduces_pitch_motion():
    frames = fixture()
    assert frames.shape[1] == 56
    assert np.std(frames[:, 4]) > 4
    stats = motion({0: frames})
    assert set(stats) == {"meta", "curves", "index"} and stats["curves"].shape[1] == 2
    assert len(stats["meta"]) == 2 and stats["index"][-1] == len(stats["curves"])


def test_supervised_response_loss_and_seeded_render():
    torch.set_num_threads(2)
    torch.manual_seed(8)
    data = fixture()
    model = Envelope()
    x, y, mask = map(torch.from_numpy, samples(data))
    loss = losses(model(x), y, mask).mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(model.net[0].weight.grad).all()
    bank = motion({0: data})
    bank["residual"] = np.eye(40)
    player = Performer(model, bank, np.zeros(40))
    note = {"pitch": 71, "hold": 0.46, "start": 0.1, "velocity": 73, "part": 0}
    control, _, _ = player.controls(note, None, np.random.default_rng(42))
    assert inputs(control).shape[1] == 78
    assert np.all(control[:, 0] == 71)
    harmonics, air = predict(model, control)
    np.testing.assert_allclose(np.linalg.norm(harmonics, axis=1), 1.0, atol=1e-6)
    assert air.shape == (len(control), 9)
    first, chosen = player.play([note], RATE)
    second, again = player.play([note], RATE)
    assert chosen == again and not first[:4000].any()
    assert np.max(abs(first)) > 0 and np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
