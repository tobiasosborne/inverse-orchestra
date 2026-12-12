"""Whole-track time and Fourier verification and constrained stereo EQ.
All metrics are computed on the unscaled float renders at the recording rate.
"""

import itertools
import json
import time

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import gaussian_filter1d

from .analysis import OUT
from .wave import tensor


def fftlen(n):
    return 1 << (int(n) - 1).bit_length()


def bands(size, rate):
    # Roughly one-third octave between 25 Hz and 20 kHz.
    return np.unique(
        np.r_[0, np.rint(np.geomspace(25, 20000, 32) * size / rate).astype(int), size // 2 + 1]
    )


def fit_eq(a, b, rate):
    size = fftlen(len(a))
    edges = bands(size, rate)
    A = torch.fft.rfft(a, n=size)
    B = torch.fft.rfft(b, n=size)
    products = 0.55 * (A.real * B.real + A.imag * B.imag) + 0.45 * A.abs() * B.abs()
    energy = B.abs().square()
    # Full-spectrum weighting of real FFT endpoints.
    for z in [products, energy]:
        z[0] *= 0.5
        z[-1] *= 0.5
    totals = (
        torch.stack(
            [
                torch.stack((products[i:j].sum(), energy[i:j].sum()))
                for i, j in itertools.pairwise(edges)
            ]
        )
        .cpu()
        .numpy()
    )
    ridge = totals[:, 1] * 0.03 + np.max(totals[:, 1]) * 1.0e-6
    g = (totals[:, 0] + ridge) / (totals[:, 1] + ridge)
    return gaussian_filter1d(g.clip(0.70, 1.42), 0.72)


def apply_eq(wave, rate, gain):
    size = fftlen(len(wave))
    edges = bands(size, rate)
    centers = (edges[:-1] + edges[1:]) // 2
    z = torch.fft.rfft(wave, n=size)
    z[: centers[0]] *= float(gain[0])
    for j, (a, b) in enumerate(itertools.pairwise(centers)):
        z[a:b] *= torch.linspace(
            float(gain[j]), float(gain[j + 1]), int(b - a) + 1, device=z.device
        )[:-1]
    z[centers[-1] :] *= float(gain[-1])
    return torch.fft.irfft(z, n=size)[: len(wave)]


def measure(a, b, am):
    n = fftlen(len(a))
    delta = a - b
    d = (am - torch.fft.rfft(b, n=n).abs()).square()
    # By Parseval, (2*sum - endpoints) / n is in sample-energy units.
    return np.array(
        [
            float(delta.square().sum()),
            float((d.sum() * 2 - d[0] - d[-1]) / n),
            float((a * b).sum()),
            float(b.square().sum()),
            float(b.abs().max()),
        ]
    )


def stats(x, rate, path):
    names = ("initial", "dry", "fit", "final", "pursuit")
    out = np.empty_like(x)
    rows = {k: [] for k in (*names, "master")}
    gain = []
    energy = 0.0
    for ch in range(x.shape[1]):
        a = tensor(x[:, ch].copy())
        energy += float(a.square().sum())
        am = torch.fft.rfft(a, n=fftlen(len(a))).abs()
        for name in names:
            y, r = sf.read(path / (name + ".wav"), dtype="float32", always_2d=True)
            assert x.shape == y.shape and r == rate
            b = tensor(y[:, ch].copy())
            del y
            rows[name].append(measure(a, b, am))
        eq = fit_eq(a, b, rate)
        best = rows["pursuit"][-1]
        loss = 0.55 * best[0] + 0.45 * best[1]
        selected = b
        selected_eq = np.ones_like(eq)
        for step in (1.0, 0.5):
            coeff = 1 + (eq - 1) * step
            tmp = apply_eq(b, rate, coeff)
            current = measure(a, tmp, am)
            trial = 0.55 * current[0] + 0.45 * current[1]
            if trial < loss:
                loss = trial
                selected = tmp
                selected_eq = coeff
                best = current
        rows["master"].append(best)
        gain.append(selected_eq.tolist())
        out[:, ch] = selected.cpu().numpy()
        del a, am, b, tmp, selected
        torch.cuda.empty_cache()
    metrics = {}
    for name, pairs in rows.items():
        err, mag, cross, y2, _ = np.sum(pairs, 0)
        metrics[name] = {
            "time_nmse": err / energy,
            "fourier_nmse": mag / energy,
            "combined": (0.55 * err + 0.45 * mag) / energy,
            "correlation": cross / np.sqrt(energy * y2),
            "snr_db": 10 * np.log10(energy / err),
            "peak": float(np.max(pairs, 0)[-1]),
        }
    sf.write(path / "master.wav", out, rate, subtype="FLOAT")
    return {
        "energy": energy,
        "frames": len(x),
        "rate": rate,
        "fft_size": fftlen(len(x)),
        "gain": gain,
        "metrics": metrics,
    }


def main(order):
    torch.set_num_threads(3)
    for i in order:
        start = time.monotonic()
        path = OUT / i
        x, sr = sf.read(f"data/mahler/{i}.mp3", dtype="float32", always_2d=True)
        record = stats(x, sr, path)
        (path / "master.json").write_text(json.dumps(record, indent=2))
        print(i, round(time.monotonic() - start, 1), record["metrics"]["master"], flush=True)
        del x


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] or "41235")
