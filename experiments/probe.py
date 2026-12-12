"""Blind feature extraction. No test annotation tables are read here."""

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from orchestra.corpus import material

from .bounds import CACHE
from .simulator import BASES, DEVICE, SEED, SR, Simulator, adapt, model, setup

WAV = Path("data/bsed/BSED_1.0/02_Audio/wav_44100_440Hz")


def load_wave(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.tensor(soxr.resample(x, sr, SR), device=DEVICE)


def spatial(wave, m):
    """Harmonic-bin complex left/right covariance over the first 220 ms."""
    if wave.shape[1] == 1:
        wave = wave.expand(-1, 2)
    y = torch.stft(
        wave.T.contiguous(),
        n_fft=2048,
        hop_length=320,
        window=torch.hann_window(2048, device=DEVICE),
        return_complex=True,
        pad_mode="constant",
    )
    features = []
    for start in range(0, len(m), 384):
        block = m[start : start + 384]
        onset = torch.tensor(block[:, 0], device=DEVICE)
        f = 440 * 2 ** ((torch.tensor(block[:, 2], device=DEVICE) - 69) / 12)
        hz = f[:, None] * torch.arange(1, 11, device=DEVICE)
        fr = torch.round(onset * 50).long()[:, None] + torch.arange(11, device=DEVICE)
        bin0 = torch.round(hz * 2048 / SR).long()
        tap = bin0[:, :, None] + torch.arange(-1, 2, device=DEVICE)
        v = y[:, tap.clamp(1, 1024)[:, :, :, None], fr.clamp(0, y.shape[2] - 1)[:, None, None, :]]
        L, R = v
        a = L.abs().square().sum((2, 3))
        b = R.abs().square().sum((2, 3))
        cross = (L.conj() * R).sum((2, 3))
        total = a + b + 1.0e-9
        weight = total.sqrt() * (hz < 7700)
        pan = (b - a) / total
        cov = cross * 2 / total
        cues = torch.stack([pan, cov.real, cov.imag, cov.abs(), pan.abs()], 2)
        out = []
        for sel in (slice(0, 10), slice(0, 2), slice(2, 5), slice(5, 10)):
            x, w = cues[:, sel, :], weight[:, sel, None]
            w = w / (w.sum(1, keepdim=True) + 1.0e-8)
            mean = (x * w).sum(1)
            out.extend([mean, (((x - mean[:, None]) ** 2 * w).sum(1)).sqrt()])
        features.append(torch.cat(out, 1).cpu().numpy())
    return np.vstack(features)


def load_models():
    nets = {}
    for name in BASES:
        net = model()
        net.load_state_dict(
            torch.load(CACHE / f"{name}.pt", map_location=DEVICE, weights_only=True)
        )
        nets[name] = net.eval()
    return nets


def probes(sim, nets, audio, meta, other):
    x, p = sim.patches(audio.mean(1), meta)
    values = {"stereo": spatial(audio, meta), "harmonics": x.cpu().numpy()}
    # A matched-compute control uses unrelated unlabeled material.
    versions = {
        **nets,
        "other": adapt(sim, nets["room"], other.mean(1)),
        "self": adapt(sim, nets["room"], audio.mean(1)),
    }
    with torch.no_grad():
        for key, net in versions.items():
            logits = net(x).masked_fill(~sim.allowed[p], -1.0e4)
            values[key] = torch.softmax(logits / 2.0, dim=-1).cpu().numpy()
    return values


def run(paths):
    setup(SEED)
    nets = load_models()
    sim = Simulator()
    train = material("train")
    dest = CACHE / "probes"
    dest.mkdir(parents=True, exist_ok=True)
    for i, (path, wav) in enumerate(paths):
        file = dest / (path.stem + ".npz")
        if file.exists():
            continue
        meta = np.load(path)["meta"]
        unrelated = train[(i * 13 + 17) % len(train)]
        if path.name[:7] == unrelated.name[:7]:
            unrelated = train[(i * 13 + 21) % len(train)]
        other = load_wave(WAV / (unrelated.stem + ".wav"))
        x = load_wave(wav)
        out = probes(sim, nets, x, meta, other)
        np.savez_compressed(file, **out, control=unrelated.stem)
        print(path.stem, len(meta), flush=True)


if __name__ == "__main__":
    run(
        [
            (p, WAV / (p.stem + ".wav"))
            for split in ("train", "dev", "test")
            for p in material(split)
        ]
    )
