"""Every part that registers itself with the chain must pass these. No recordings or weights needed."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from chain import bench, corpus, losses
from chain.analysis import harmonic_levels, loudness, segment, track_f0
from chain.dsp import harmonics, noise
from chain.fit import crop, fit, stack
from chain.signal import HOP, SR, Notes, Signal, midi_to_hz
from chain.stage import SCOPES, Chain, Ensemble, build, discover, load, save

PARTS = sorted(k for k in discover() if k[0] != "recipe")


def notes(*rows):
    t = torch.tensor(rows, dtype=torch.float32).T[:, None]
    return Notes(*t, torch.ones_like(t[0]))


def phrase(frames=125, batch=1):
    n = notes((0.05, 0.24, 60.0, -20.0), (0.25, 0.45, 64.0, -24.0))
    t = torch.arange(frames) / 250
    f0 = midi_to_hz(torch.where(t < 0.25, 60.0, 64.0))[None]
    s = Signal(
        notes=n,
        f0=f0,
        loudness=torch.full((1, frames), -20.0),
        voicing=torch.ones(1, frames),
        audio=0.1 * harmonics(f0, torch.ones(1, frames, 3))[:, None],
        code=torch.zeros(1, 64),
        extra={"frames": frames},
    )
    return stack([s] * batch) if batch > 1 else s


def part(kind, name):
    cls = discover()[kind, name]
    if any(not Path(p).exists() for p in cls.requires):
        pytest.skip(f"needs {cls.requires}")
    options = {"frames": 125} if (kind, name) == ("performer", "curves") else {}
    return build(f"{kind}/{name}", **options)


@pytest.mark.parametrize("kind,name", PARTS)
def test_part_keeps_the_contract(kind, name):
    torch.manual_seed(0)
    stage, s = part(kind, name), phrase()
    missing = [x for x in stage.needs if not s.has(x)]
    assert not missing, f"unknown needs {missing}"
    out = stage(s)
    for given in stage.gives:
        x = getattr(out, given)
        assert x is not None and torch.isfinite(x).all()
    if "audio" in stage.gives:
        assert out.audio.shape[0] == 1 and out.audio.shape[-1] == 125 * HOP
    assert {stage.scope_of(n) for n, _ in stage.named_parameters()} <= set(SCOPES)
    assert torch.isfinite(torch.as_tensor(stage.prior()))


@pytest.mark.parametrize("name", [n for k, n in PARTS if k == "voice"])
def test_voice_passes_gradients_to_controls_and_parameters(name):
    stage, s = part("voice", name), phrase()
    f0, level = s.f0.clone().requires_grad_(), s.loudness.clone().requires_grad_()
    out = stage(s.with_(f0=f0, loudness=level)).audio
    losses.default(out, s.audio).backward()
    reached = [x.grad for x in (f0, level) if x.grad is not None]
    reached += [p.grad for p in stage.parameters() if p.grad is not None]
    assert reached and all(torch.isfinite(g).all() for g in reached)
    assert any(g.abs().sum() > 0 for g in reached)


def test_full_chain_reaches_note_times():
    chain = Chain(
        {
            "performer": "performer/rules",
            "voice": "voice/additive",
            "room": "space/room",
            "mic": "space/mic",
        },
        given=("notes",),
    )
    n = notes((0.05, 0.40, 60.0, -20.0))
    onset = n.onset.clone().requires_grad_()
    pitch = n.pitch.clone().requires_grad_()
    s = Signal(notes=Notes(onset, n.offset, pitch, n.level, n.mask), extra={"frames": 125})
    losses.default(chain(s).audio, phrase().audio).backward()
    assert onset.grad.abs().sum() > 0 and pitch.grad.abs().sum() > 0


def test_chain_refuses_parts_that_do_not_fit():
    with pytest.raises(ValueError, match="needs"):
        Chain({"room": "space/room"})
    with pytest.raises(KeyError, match="voice/additive"):
        build("voice/nothing")


def test_scopes_freeze_the_rest():
    chain = Chain({"voice": "voice/additive", "room": "space/room"})
    chosen = chain.only("recording")
    assert chosen and all(p.requires_grad for p in chosen)
    assert not any(p.requires_grad for p in chain.voice.parameters())
    assert chain.count("player") + chain.count("recording") == chain.count()


def test_fitting_lowers_the_error():
    torch.manual_seed(1)
    s = phrase(250)
    k = torch.arange(1, 13)
    target = 0.1 * harmonics(s.f0, (1 / k**2).expand(1, 250, 12))[:, None]
    chain = Chain({"voice": build("voice/additive", seed=1)})
    level = loudness(target[:, 0])
    history = fit(
        chain,
        s.with_(loudness=level),
        target,
        ("player",),
        steps=25,
        batch=1,
        seconds=0.5,
        preroll=0,
    )
    assert history[-1][1] < 0.8 * history[0][1]


def test_ensemble_returns_stems_that_sum_to_the_mix():
    whole = Ensemble({"a": {"voice": "voice/additive"}, "b": {"voice": "voice/additive"}})
    out = whole({"a": phrase(), "b": phrase()})
    assert torch.allclose(sum(out.extra["stems"].values()), out.audio)


def test_save_and_load(tmp_path):
    chain = Chain({"voice": build("voice/additive", seed=3), "mic": "space/mic"})
    with torch.no_grad():
        chain.mic.curve += 1.5
    save(chain, tmp_path / "x.pt", source="test")
    again = load(tmp_path / "x.pt")
    assert torch.allclose(again(phrase()).audio, chain(phrase()).audio) and again.notes == {
        "source": "test"
    }


def test_crop_moves_notes_with_the_audio():
    s = phrase()
    c = crop(s, 25, 50)
    assert c.frames == 50 and c.audio.shape[-1] == 50 * HOP
    assert torch.allclose(c.notes.onset, s.notes.onset - 0.1)


def test_pitch_level_and_notes_are_measured_correctly():
    t = np.arange(SR) / SR
    x = np.where(t < 0.5, np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)) * 0.2
    x = torch.tensor(x, dtype=torch.float32)
    f0, voicing = track_f0(x)
    assert abs(1200 * np.log2(f0[60] / 220)) < 5 and abs(1200 * np.log2(f0[190] / 330)) < 5
    level = loudness(x[None])[0].numpy()
    assert abs(level[60] - 20 * np.log10(0.2 / np.sqrt(2))) < 0.1
    assert segment(f0, voicing, level)[:, 2].round().tolist() == [57, 64]
    h, _ = harmonic_levels(x[None], torch.tensor(f0)[None], count=2)
    assert abs(h[0, 6, 0] - 20 * np.log10(0.2)) < 0.3 and h[0, 6, 1] < -60


def test_noise_has_unit_power():
    assert abs(noise(torch.ones(1, 1000, 8), seed=1).std() - 1) < 0.03


def test_bench_players_are_held_out_of_pretraining():
    cases = json.loads(bench.CASES.read_text())
    assert cases
    for case in cases.values():
        assert corpus.held_out(case["player"])
        pieces = {key.split("/")[1].split("-")[0] for key, *_ in case["test"]}
        assert case["adapt"][0].split("/")[1].split("-")[0] not in pieces


def test_score_is_zero_for_the_recording_itself():
    s = phrase(250)
    r = bench.score(s.audio[:, 0], s.audio[:, 0], s)
    assert r["mel_db"] == 0 and r["timbre_db"] == 0 and r["level_db"] == 0 and r["pitch_wrong"] == 0
