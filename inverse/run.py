"""Waveform-in-the-loop score selection and replay."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .wave import BLOCK, OUT, OVER, Objective, Synth, atoms, optimize, tensor

FIELDS = ["combined", "sample_nmse", "fft_magnitude", "stft_1024", "stft_8192"]
CANDIDATES = ("fixed", "edited")


def blocks(n):
    lo = 0
    while lo < n:
        hi = min(n, lo + BLOCK)
        if n - hi < 2 * OVER:
            hi = n
        yield lo, hi
        if hi == n:
            break
        lo = hi - OVER


def fold(dst, buf, lo, hi):
    if lo == 0:
        dst[lo:hi] = buf
    else:
        ramp = np.sin(np.linspace(0, np.pi / 2, OVER, dtype="f"))[:, None] ** 2
        dst[lo : lo + OVER] *= 1 - ramp
        dst[lo : lo + OVER] += buf[:OVER] * ramp
        dst[lo + OVER : hi] = buf[OVER:]


def prepare(audio):
    if audio.shape[1] == 1:
        return np.repeat(audio, 2, axis=1)
    return audio[:, :2]


def render_block(d, lo, hi, source, steps, store):
    sr = int(d["sr"])
    target = Objective(tensor(source.T.copy()))
    record = {"lo": lo, "hi": hi, "energy": float(target.energy)}
    first = Synth(atoms(d, "initial", lo, hi - lo), sr, hi - lo)
    x = first.render(first.init)
    record["initial"] = target.losses(x).tolist()
    signal = {"initial": x.T.cpu().numpy()}
    del first
    best = float("inf")
    for stage in CANDIDATES:
        lay = atoms(d, stage, lo, hi - lo)
        model = Synth(lay, sr, hi - lo)
        z, hist = optimize(model, target, steps)
        record[stage] = hist
        if hist[-1][0] < best:
            best = hist[-1][0]
            key = stage
            chosen = z.detach().cpu().numpy()
            signal["fit"] = model.render(z).T.cpu().numpy()
            signal["dry"] = model.render(model.init).T.cpu().numpy()
    record["choice"] = key
    record["coefficients"] = int(chosen.size)
    if store:
        np.save(store / f"{lo:09}.npy", chosen)
    return record, signal


def run(path, folder, steps=24, save=True):
    torch.set_num_threads(3)
    start = time.monotonic()
    d = dict(np.load(folder / "performance.npz"))
    sr = int(d["sr"])
    n = int(d["length"])
    store = folder / "controls" if save else None
    if store:
        store.mkdir(exist_ok=True, parents=True)
    records = []
    signals = {k: np.empty((n, 2), "f") for k in ("initial", "dry", "fit")}
    with sf.SoundFile(path) as f:
        assert f.samplerate == sr
        for bi, (lo, hi) in enumerate(blocks(n)):
            f.seek(lo)
            audio = prepare(f.read(hi - lo, dtype="float32", always_2d=True))
            if len(audio) != hi - lo:
                raise ValueError(f"Bad source length at {lo}")
            record, buf = render_block(d, lo, hi, audio, steps, store)
            for k, destination in signals.items():
                fold(destination, buf[k], lo, hi)
            records.append(record)
            if bi % 5 == 0 or hi == n:
                print(
                    folder.name,
                    "block",
                    bi,
                    round(hi / sr, 1),
                    "s",
                    record["choice"],
                    round(record[record["choice"]][-1][0], 5),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    for k, y in signals.items():
        assert np.isfinite(y).all()
        sf.write(folder / (k + ".wav"), y, sr, subtype="FLOAT")
    (folder / "loop.json").write_text(
        json.dumps({"fields": FIELDS, "steps": steps, "windows": records}, indent=1)
    )
    print(
        folder,
        "elapsed",
        round(time.monotonic() - start, 1),
        "peak CUDA MB",
        round(torch.cuda.max_memory_allocated() / 1e6),
        flush=True,
    )


def replay(folder, filename):
    """Synthesize the whole performance again, without any original audio."""
    torch.set_num_threads(3)
    d = dict(np.load(folder / "performance.npz"))
    sr = int(d["sr"])
    n = int(d["length"])
    output = np.empty((n, 2), "f")
    log = json.loads((folder / "loop.json").read_text())
    for record in log["windows"]:
        lo = record["lo"]
        hi = record["hi"]
        s = Synth(atoms(d, record["choice"], lo, hi - lo), sr, hi - lo)
        z = tensor(np.load(folder / "controls" / f"{lo:09}.npy"), torch.complex64)
        if z.shape != s.init.shape or not torch.all(z.abs() <= s.cap + 0.00001):
            raise ValueError("Control envelope mismatch")
        fold(output, s.render(z).T.cpu().numpy(), lo, hi)
    sf.write(filename, output, sr, subtype="FLOAT")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("movements", nargs="*")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    for i in args.movements or "41235":
        if args.replay:
            replay(OUT / i, OUT / i / "replay.wav")
        else:
            run(Path(f"data/mahler/{i}.mp3"), OUT / i, args.steps)


if __name__ == "__main__":
    main()
