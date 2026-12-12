"""Reconstruct the concert from cached oscillator controls, then fit a desk
per movement. The detailed audio layer has its own channel, separate from
the hypothesized sections. A single mix setting is used throughout a movement.
"""

import json
import time

import numpy as np
import soundfile as sf
import torch

from .analysis import OUT
from .desk import SR, Console
from .master import apply_eq, fftlen, measure
from .mix import fit
from .replay import layers
from .run import blocks, fold
from .tracks import groups, separate
from .wave import DEVICE, Objective, Synth, atoms, tensor


@torch.no_grad()
def multitrack(folder):
    perf = dict(np.load(folder / "performance.npz"))
    loop = json.loads((folder / "loop.json").read_text())
    n = int(perf["length"])
    assert int(perf["sr"]) == SR
    out = np.empty((8, n, 2), np.float32)
    extra = []
    for layer in layers(folder):
        extra.append((layer, np.load(layer / "detail" / "tones.npy")))
    for b, (lo, hi) in enumerate(blocks(n)):
        stage = loop["windows"][b]["choice"]
        schedule = atoms(perf, stage, lo, hi - lo)
        s = Synth(schedule, SR, hi - lo)
        z = tensor(np.load(folder / "controls" / f"{lo:09}.npy"), torch.complex64)
        names, parts = groups(perf, schedule, stage, False)
        direct = separate(s, z, parts, len(names))
        detail = torch.zeros_like(direct[0])
        for layer, notes in extra:
            perf["detail"] = notes
            model = Synth(atoms(perf, "detail", lo, hi - lo), SR, hi - lo)
            detail += model.render(
                tensor(np.load(layer / "detail" / f"{lo:09}.npy"), torch.complex64)
            )
        channels = torch.cat([direct, detail[None]], 0).transpose(1, 2).cpu().numpy()
        for j in range(len(channels)):
            fold(out[j], channels[j], lo, hi)
    return names + ["Detail"], out


@torch.no_grad()
def apply_desk(x, names, cfg):
    # The extra preceding second carries compressor and reverb state.
    desk = Console(names, DEVICE, cfg)
    n = x.shape[1]
    out = np.empty((n, 2), "f")
    for lo, hi in blocks(n):
        begin = max(0, lo - SR)
        buf = tensor(x[:, begin:hi].transpose(0, 2, 1).copy())
        wet = desk(buf).T.cpu().numpy()
        fold(out, wet[lo - begin :], lo, hi)
    return out


@torch.no_grad()
def master(dry, wet, config):
    mixed = np.empty_like(dry)
    fraction = config["wet"]
    for c in range(2):
        a = tensor(dry[:, c].copy())
        b = tensor(wet[:, c].copy())
        mixed[:, c] = (
            apply_eq(a + fraction * (b - a), SR, np.asarray(config["eq"][c])).cpu().numpy()
        )
    return mixed


@torch.no_grad()
def select(dry, wet, reference, eq):
    fractions = np.array([0.0, 0.125, 0.25, 0.5, 0.75, 1.0])
    trials = np.zeros((len(fractions), 2))
    energy = 0.0
    for ch in range(2):
        a = tensor(reference[:, ch].copy())
        size = fftlen(len(a))
        energy += float(a.square().sum())
        am = torch.fft.rfft(a, n=size).abs()
        b = apply_eq(tensor(dry[:, ch].copy()), SR, np.asarray(eq[ch]))
        c = apply_eq(tensor(wet[:, ch].copy()), SR, np.asarray(eq[ch]))
        for j, amount in enumerate(fractions):
            trials[j] += measure(a, b + float(amount) * (c - b), am)[:2]
        del a, b, c, am
    trials /= energy
    total = trials @ np.array([0.55, 0.45])
    return {
        "wet": float(fractions[total.argmin()]),
        "eq": eq,
        "fractions": fractions.tolist(),
        "losses": trials.tolist(),
        "combined": total.tolist(),
    }


def concert(i, replay=False):
    start = time.monotonic()
    folder = OUT / i
    names, channels = multitrack(folder)
    dry = channels.sum(0)
    if not replay:
        ref, sr = sf.read(f"data/mahler/{i}.mp3", dtype="float32", always_2d=True)
        assert sr == SR and ref.shape == dry.shape
        # Six 3 s excerpts covering distinct regions. Avoid fitting applause.
        spans = [
            slice(j, j + 3 * SR)
            for j in np.linspace(int(0.06 * len(ref)), int(0.92 * len(ref)), 6).astype(int)
        ]
        a = tensor(np.concatenate([channels[:, s] for s in spans], 1).transpose(0, 2, 1).copy())
        b = tensor(np.concatenate([ref[s] for s in spans], 0).T.copy())
        config, hist = fit(names, a, Objective(b), steps=60)
    else:
        saved = json.loads((folder / "concert.json").read_text())
        config = saved["console"]
    wet = apply_desk(channels, names, config)
    del channels
    if not replay:
        eq = json.loads((folder / "master.json").read_text())["gain"]
        result = select(dry, wet, ref, eq)
        result.update(console=config, trajectory=hist)
        (folder / "concert.json").write_text(json.dumps(result, indent=2))
    else:
        result = saved
    output = master(dry, wet, result)
    if replay and not (folder / "console.wav").is_file():
        sf.write(folder / "console.wav", output, SR, subtype="FLOAT")
        print(i, "reconstructed from controls", len(output), flush=True)
    elif replay:
        old, _ = sf.read(folder / "console.wav", dtype="float32", always_2d=True)
        rms = np.sqrt(np.mean((old - output) ** 2, dtype=np.float64))
        print(i, "replay error", float(rms), flush=True)
        assert rms < 1.0e-5
        (folder / "console-replay.json").write_text(
            json.dumps({"rms_error": float(rms), "frames": len(output)})
        )
    else:
        sf.write(folder / "console.wav", output, SR, subtype="FLOAT")
        print(
            i,
            "wet",
            result["wet"],
            "combined",
            result["combined"],
            "elapsed",
            round(time.monotonic() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(3)
    for i in [a for a in sys.argv[1:] if a != "--replay"] or "41235":
        concert(i, "--replay" in sys.argv)
