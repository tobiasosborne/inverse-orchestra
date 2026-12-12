"""Look for coherent missing tones in the literal waveform residual.
Only fresh oscillator events are allowed in this refinement layer. No
residual samples or spectrogram tiles are saved in the instrument patch.
"""

import json

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import binary_closing, gaussian_filter1d, maximum_filter1d

from orchestra.parts import PARTS, PERC

from .analysis import FPS, OUT, dictionary, kernels, signal_features
from .run import blocks, fold
from .wave import DEVICE, Objective, Synth, atoms, optimize, tensor


def propose(residual, d, relax=1.0):
    y, _, level, _ = signal_features(residual, int(d["sr"]))
    # Amplitudes are in units of local total concert RMS.
    y *= (level / d["level"])[:, None]
    bank = dictionary(d["model"], kernels(float(d["tuning"])))
    valid = np.array(
        [
            [k != PERC and part.low <= p <= part.high for p in range(128)]
            for k, part in enumerate(PARTS)
        ]
    )
    # Keep one likely instrument per active pitch. Search matching kernels
    # only in their playable ranges. Local maximum and persistence matter.
    k, p = np.where(valid)
    templates = tensor(bank[k, p])
    pitches = torch.as_tensor(p, dtype=torch.long, device=DEVICE)
    all_scores = []
    all_labels = []
    for i in range(0, len(y), 2048):
        s = tensor(y[i : i + 2048]) @ templates.T
        top = torch.zeros((len(s), 128), device=DEVICE)
        top.scatter_reduce_(1, pitches[None].expand_as(s), s, "amax")
        winner = s == top[:, pitches]
        idx = torch.zeros_like(top, dtype=torch.long)
        idx.scatter_reduce_(
            1,
            pitches[None].expand_as(s),
            winner.long() * (torch.as_tensor(k, device=DEVICE)[None] + 1),
            "amax",
        )
        all_scores.append(top.cpu().numpy())
        all_labels.append(idx.cpu().numpy().astype(np.int16) - 1)
    strength = np.vstack(all_scores)
    labels = np.vstack(all_labels)
    smooth = gaussian_filter1d(strength, 0.82, axis=0)
    # Reject crowded aliases. A proposal must stand above the local median
    # spectral match, its immediate pitch neighbors and the local noise floor.
    base = np.median(smooth[:, 35:90], axis=1)
    threshold = np.maximum(0.056 * relax, (1.25 + 0.65 * relax) * base)
    rank = np.partition(smooth, -3, axis=1)[:, -3]
    peaks = (smooth >= maximum_filter1d(smooth, 3, axis=1)) & (
        smooth >= np.maximum(rank, threshold)[:, None]
    )
    active = binary_closing(peaks, structure=np.ones((3, 1)))
    rows = []
    for pitch in range(23, 105):
        edges = np.flatnonzero(np.diff(np.r_[False, active[:, pitch], False].astype(int)))
        for a, b in edges.reshape(-1, 2):
            if b - a < (3 if relax >= 1 else 2):
                continue
            val = smooth[a:b, pitch]
            good = labels[a:b, pitch] >= 0
            if not np.any(good):
                continue
            part = np.bincount(labels[a:b, pitch][good], weights=val[good] ** 2).argmax()
            if val.max() < 0.075 * relax:
                continue
            amount = np.quantile(val, 0.7)
            rows.append(
                [
                    max(0, (a - 0.5) / FPS),
                    min((b - 0.5) / FPS, int(d["length"]) / int(d["sr"])),
                    pitch,
                    part,
                    amount,
                    0,
                    -1,
                ]
            )
    return np.array(sorted(rows)).reshape(-1, 7)


def refine(x, fit, d, folder=None, steps=16, relax=1.0):
    sr = int(d["sr"])
    notes = propose(x - fit, d, relax)
    perf = {**d, "detail": notes}
    out = np.empty_like(fit)
    stats = []
    if folder:
        (folder / "detail").mkdir(exist_ok=True, parents=True)
        np.save(folder / "detail" / "tones.npy", notes)
    for lo, hi in blocks(len(x)):
        s = Synth(atoms(perf, "detail", lo, hi - lo), sr, hi - lo)
        target = Objective(tensor(x[lo:hi].T.copy()))
        base = tensor(fit[lo:hi].T.copy())
        z, hist = optimize(s, target, steps, base)
        if folder:
            np.save(folder / "detail" / f"{lo:09}.npy", z.cpu().numpy())
        fold(out, s.render(z).T.cpu().numpy(), lo, hi)
        stats.append(
            {
                "lo": lo,
                "hi": hi,
                "energy": float(target.energy),
                "losses": hist,
                "coefficients": z.numel(),
            }
        )
    return (out + fit), notes, stats


def run(i):
    import time

    start = time.monotonic()
    folder = OUT / i
    d = dict(np.load(folder / "performance.npz"))
    x, sr = sf.read(f"data/mahler/{i}.mp3", dtype="float32", always_2d=True)
    fit, sr2 = sf.read(folder / "fit.wav", dtype="float32", always_2d=True)
    assert sr == sr2 and x.shape == fit.shape
    out, notes, stats = refine(x, fit, d, folder)

    def ratio(a):
        return np.sum((x - a) ** 2, dtype=np.float64) / np.sum(x**2, dtype=np.float64)

    before, after = ratio(fit), ratio(out)
    print(
        i,
        len(notes),
        float(before),
        float(after),
        abs(out).max(),
        round(time.monotonic() - start, 1),
        flush=True,
    )
    assert after <= before + 1.0e-7
    sf.write(folder / "final.wav", out, sr, subtype="FLOAT")
    (folder / "detail.json").write_text(
        json.dumps({"records": stats, "tones": len(notes), "nmse": after}, indent=1)
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(3)
    for i in sys.argv[1:] or "41235":
        run(i)
