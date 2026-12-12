"""Rebuild the optimized performance solely from compact synthesis controls."""

import argparse
import json

import numpy as np
import soundfile as sf
import torch

from .analysis import OUT
from .master import apply_eq
from .run import blocks, fold
from .wave import Synth, atoms, tensor


def layers(folder):
    yield folder
    for extra in json.loads((folder / "pursuit.json").read_text()):
        if extra["accepted"]:
            yield folder / extra["path"]


def replay(folder, verify=False, save=None):
    """No original recording or mixture FFT is used here."""
    perf = dict(np.load(folder / "performance.npz"))
    n, sr = int(perf["length"]), int(perf["sr"])
    loop = json.loads((folder / "loop.json").read_text())
    eq = json.loads((folder / "master.json").read_text())["gain"]
    out = np.zeros((n, 2), np.float32)
    total = 0
    for layer in [None, *layers(folder)]:
        if layer is not None:
            perf["detail"] = np.load(layer / "detail" / "tones.npy")
        signal = np.empty_like(out)
        for bi, (lo, hi) in enumerate(blocks(n)):
            key = "detail" if layer is not None else loop["windows"][bi]["choice"]
            part = (layer / "detail" if layer is not None else folder / "controls") / f"{lo:09}.npy"
            model = Synth(atoms(perf, key, lo, hi - lo), sr, hi - lo)
            z = tensor(np.load(part), torch.complex64)
            if z.shape != model.init.shape or not torch.all(z.abs() <= model.cap + 1.0e-5):
                raise ValueError(f"Controls outside support {part}")
            total += z.numel()
            fold(signal, model.render(z).T.cpu().numpy(), lo, hi)
        out += signal
    del signal
    for c in range(2):
        out[:, c] = apply_eq(tensor(out[:, c].copy()), sr, np.asarray(eq[c])).cpu().numpy()
    if save is not None:
        sf.write(save, out, sr, subtype="FLOAT")
    if verify:
        master, rate = sf.read(folder / "master.wav", dtype="float32", always_2d=True)
        assert rate == sr and master.shape == out.shape
        mx = float(np.max(abs(out - master)))
        rms = float(np.sqrt(np.mean((out - master) ** 2, dtype=np.float64)))
        assert rms < 1.0e-5
        rec = {
            "complex_coefficients": total,
            "frames": n,
            "rate": sr,
            "replay_peak_error": mx,
            "replay_rms_error": rms,
        }
        (folder / "verified.json").write_text(json.dumps(rec, indent=2))
        print(folder, rec, flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movements", nargs="*")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    for i in args.movements or "12345":
        replay(OUT / i, args.verify, save=None if args.verify else OUT / i / "replay.wav")
