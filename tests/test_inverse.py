import numpy as np
import pytest
import torch

from inverse.desk import Console
from inverse.master import apply_eq, bands
from inverse.run import BLOCK, blocks, fold
from inverse.wave import DEVICE, HOP, WIN, Objective, Synth, optimize, tensor


def tone(length=24000):
    frames = int(np.ceil(length / HOP)) + 3
    k = 39
    frequency = 48000 * k / WIN
    phase = np.exp(2j * np.pi * k * (np.arange(frames) - 1) * HOP / WIN)
    layout = {
        "nframes": frames,
        "index": np.arange(frames),
        "hz": np.full(frames, frequency),
        "cap": np.full(frames, 0.7),
        "initial": np.column_stack([phase, phase]) * 0.2,
    }
    return Synth(layout, 48000, length), frequency


def test_sine_phase_level_and_stereo():
    s, f = tone()
    y = s.render(s.init)
    expected = 0.2 * np.cos(2 * np.pi * f * np.arange(s.length) / 48000)
    assert np.max(abs(y[0].cpu().numpy() - expected)) < 1e-5
    assert torch.allclose(y[0], y[1])


def test_objective_and_actual_descent():
    s, _ = tone()
    y = s.render(s.init * 1.6j)
    obj = Objective(y)
    assert obj.losses(y).max().item() == pytest.approx(0, abs=1e-8)
    inverted = obj.losses(-y)
    assert inverted[1].item() == pytest.approx(4.0, abs=1e-5) and inverted[2:].max() < 1.0e-6
    z, hist = optimize(s, obj, 12)
    assert np.all(np.diff(np.array(hist)[:, 0]) < 0)
    assert hist[-1][1] < hist[0][1] and hist[-1][2] < hist[0][2]
    assert torch.all(z.abs() <= s.cap + 0.00001)


def test_seam_unity():
    n = 2 * BLOCK + 123
    dst = np.empty((n, 2), "f")
    for a, b in blocks(n):
        fold(dst, np.ones((b - a, 2), "f"), a, b)
    assert np.allclose(dst, 1)


def test_frozen_console_and_gradients():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    a = torch.randn((3, 2, 16000), device=DEVICE) * 0.06
    names = ["Guitar", "Bass", "Kick"]
    desk = Console(names, DEVICE)
    y = desk(a)
    assert torch.allclose(desk(a, stems=True).sum(0), y, atol=2e-6)
    assert torch.allclose(Console(names, DEVICE, desk.export())(a), y, atol=1.0e-6)
    assert torch.allclose(desk(a, simple=True), a.sum(0), atol=1.0e-6)
    y.square().sum().backward()
    for p in desk.parameters():
        assert torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


def test_full_eq_identity():
    x = tensor(np.cos(np.arange(32123) * 0.019))
    y = apply_eq(x, 48000, np.ones(len(bands(32768, 48000)) - 1))
    assert torch.max(torch.abs(x - y)) < 2.0e-6
