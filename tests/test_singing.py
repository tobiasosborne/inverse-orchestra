import numpy as np
import pytest
import torch

from experiments.provenance import file_sha256
from experiments.singing import BINS, FRAMES, RATE, SAMPLES
from experiments.singing.measure import decision, metrics, tally
from experiments.singing.network import Singer, features, labels, load, save
from scripts.singing_fit import loss


def test_voice_features_follow_a_harmonic_pitch_and_preserve_silence():
    t = torch.arange(SAMPLES) / RATE
    audio = torch.stack([torch.sin(2 * torch.pi * 440 * t), torch.zeros_like(t)])
    x = features(audio)
    assert x.shape == (2, 32, BINS, FRAMES)
    assert torch.isfinite(x).all()
    assert x[0, 0, :, 5:-5].mean(axis=1).argmax().item() == 70
    assert x[1, :31].abs().max() == 0
    assert labels(torch.tensor([0.0, -1.0, 69.0])).tolist() == [0, -100, 71]


def test_note_f1_ignores_unknown_and_keeps_wrong_pitches():
    p = np.zeros((1, BINS, 5))
    p[:, 70, :] = 0.9
    voice = np.array([[0.9, 0.9, 0.9, 0.0, 0.9]])
    y = decision(voice, p, 0.5)
    score = metrics(tally(np.array([[69.5, 70, 0, 65, -1]]), y))
    assert score["frames"] == 4 and score["predicted"] == 3 and score["reference"] == 3
    assert score["correct"] == 1 and score["pitch_f1"] == pytest.approx(1 / 3)
    assert score["false_alarm"] == 1.0


def test_voice_portable_weights_and_target_loss(tmp_path):
    model = Singer().eval()
    x = torch.zeros((1, 32, 12, 8))
    with torch.no_grad():
        y = model(x)
    assert y.shape == (1, 13, 8)
    file = tmp_path / "model.npz"
    save(model, file, 0.6)
    other, threshold = load(file, file_sha256(file))
    assert threshold == 0.6 and torch.equal(other(x), y)
    with pytest.raises(ValueError, match="Unverified"):
        load(file, "b" * 64)
    logits = torch.zeros((1, BINS + 1, 3))
    truth = labels(torch.tensor([[0.0, -1.0, 69.0]]))
    before = loss(logits, truth)
    logits[0, 0, 0] = 9.0
    logits[0, 71, 2] = 9.0
    assert loss(logits, truth) < before


def test_long_audio_owns_all_frames_once():
    from types import SimpleNamespace

    from experiments.singing import HOP
    from experiments.singing.read import METHODS, Reader, runs

    def fake(batch):
        values = batch[:, ::HOP]
        rows = np.stack((np.ones_like(values), values), axis=1)
        return {name: rows for name in METHODS}

    reader = SimpleNamespace(read=fake)
    for length in (1, SAMPLES - 1, SAMPLES, SAMPLES + 1, 3 * SAMPLES + 135):
        x = np.arange(length, dtype=np.float32)
        result = Reader.track(reader, x, batch=2)
        assert np.array_equal(result["ensemble"][1], x[::HOP])
    track = np.array([[0.2, 0.9, 0.95, 0.1, 0.95], [65, 68, 69, 67, 71]])
    parts = runs(track, 0.7)
    assert len(parts) == 2 and parts[0]["median_pitch"] == 68.5 and parts[1]["end"] == 0.2
