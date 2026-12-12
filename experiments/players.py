"""Exploratory follow-up using real attacks from two different composers.
Evaluation for this experiment is BSED only, never PHENICX.
"""

import json

import numpy as np
import soundfile as sf
import soxr
import torch
from scipy.signal import resample

from orchestra.corpus import material, reference
from orchestra.train import targets

from .bank import SIZE, SR
from .bounds import CACHE, OUT
from .external import ROOT, STEMS
from .external import reference as source_notes
from .prior import register
from .simulator import DEVICE, SEED, STEPS, Simulator, fit, model, setup


def sources():
    samples = {}
    for composer in ("mozart", "bruckner"):
        from pathlib import Path

        notes = source_notes(Path("ph-" + composer + ".npz"))
        for label, k in STEMS.items():
            tracks = []
            for path in sorted((ROOT / "audio" / composer).glob(label + "*.wav")):
                sig, sr = sf.read(path, dtype="float32")
                tracks.append(soxr.resample(sig, sr, SR))
            if not tracks:
                continue
            bank = np.stack(tracks)
            for a, b, n, _ in notes[notes[:, 3] == k]:
                if b - a < 0.16:
                    continue
                start = max(0, round(a * SR))
                count = min(SIZE, round((b - a) * SR), bank.shape[1] - start)
                if count < 2048:
                    continue
                patch = bank[:, start : start + count]
                win = patch[:, : min(count, 4096)]
                mag = abs(np.fft.rfft(win * np.hanning(win.shape[1]), n=8192))
                freq = 440 * 2 ** ((n - 69) / 12)
                bins = np.rint(freq * 8192 / SR * np.arange(1, 7)).astype(int)
                bins = bins[bins < 4092]
                if not len(bins):
                    continue
                energy = mag**2
                matched = energy[:, (bins[:, None] + np.arange(-4, 5)).flatten()].sum(1)
                fraction = matched / (1e-8 + energy.sum(1))
                best = fraction.argmax()
                if fraction[best] < 0.23:
                    continue
                samples.setdefault(k, []).append(
                    (int(n), float(fraction[best]), patch[best].copy())
                )
    return samples


def replace(sim, samples):
    # Keep the original label, pitch and velocity index. Replace the first
    # bank's notes with close real attacks where available. Use a short fade
    # and avoid long transpositions that change the apparent instrument size.
    src = sim.samples.cpu().numpy().copy()
    n = 0
    for i, (font, k, p, v) in enumerate(sim.key.cpu().numpy()):
        if font != 0 or k not in samples:
            continue
        possible = [row for row in samples[k] if abs(row[0] - p) <= 4]
        if not possible:
            continue
        possible.sort(key=lambda t: abs(t[0] - p) - 0.95 * t[1])
        q, _, x = possible[[44, 80, 112].index(v) % len(possible)]
        x = resample(x, round(len(x) * 2 ** ((q - p) / 12)))[:SIZE]
        x[-320:] *= np.linspace(1.0, 0.0, 320)
        x[:80] *= np.linspace(0.0, 1.0, 80)
        wave = np.pad(x, (0, SIZE - len(x)))
        src[i] = wave / max(1e-7, np.sqrt((wave[: SIZE // 2] ** 2).mean()))
        n += 1
    sim.samples = torch.tensor(src, device=DEVICE)
    return n


def main():
    setup(SEED)
    sim = Simulator()
    src = sources()
    n = replace(sim, src)
    print("sources", {k: len(v) for k, v in src.items()}, "replaced", n, flush=True)
    prior = register()
    out = {
        "training_pieces": ["mozart", "bruckner"],
        "replaced": n,
        "by_instrument": {str(k): len(v) for k, v in src.items()},
        "counts": {},
    }
    for seed in range(SEED, SEED + 3):
        setup(seed)
        net = model()
        fit(sim, net, "two", STEPS, seed=seed)
        net.eval()
        torch.save(net.state_dict(), CACHE / f"players-{seed}.pt")
        for path in material("test"):
            d = np.load(path)
            y = targets(d["meta"], reference(path)[0])[:, 1:]
            candidates = np.nonzero(y.sum(1) > 0)[0]
            pitches = d["meta"][:, 2].astype(int)
            p = torch.tensor(pitches, device=DEVICE)
            features = np.load(CACHE / "probes" / path.name)
            x = torch.tensor(features["harmonics"], device=DEVICE)
            with torch.no_grad():
                q = (
                    torch.softmax(net(x).masked_fill(~sim.allowed[p], -1.0e4) / 2.0, dim=-1)
                    .cpu()
                    .numpy()
                )
            control = np.load(CACHE / ("probes" if seed == SEED else str(seed)) / path.name)["two"]
            counts = {}
            for name, est in [("replacement", q), ("two", control)]:
                for prefix, s in [("", est), ("prior_", prior[pitches] * np.sqrt(est))]:
                    counts[prefix + name] = int(y[candidates, s[candidates].argmax(1)].sum())
            out["counts"].setdefault(path.stem, []).append(dict(n=len(candidates), **counts))
        print(seed, flush=True)
    rows = out["counts"]
    out["summary"] = {}
    for k in ("replacement", "two", "prior_replacement", "prior_two"):
        vals = [
            sum(r[i][k] for r in rows.values()) / sum(r[i]["n"] for r in rows.values())
            for i in range(3)
        ]
        out["summary"][k] = {"seeds": vals, "mean": np.mean(vals)}
    for prefix in ("", "prior_"):
        grouped = []
        for group in sorted({k[:7] for k in rows}):
            part = [r for k, v in rows.items() if k.startswith(group) for r in v]
            grouped.append(
                [
                    sum(r[prefix + "replacement"] - r[prefix + "two"] for r in part),
                    sum(r["n"] for r in part),
                ]
            )
        g = np.array(grouped)
        z = g[np.random.default_rng(90731).integers(8, size=(10000, 8))].sum(1)
        out["summary"][prefix + "change"] = {
            "wins": int((g[:, 0] > 0).sum()),
            "interval": np.quantile(z[:, 0] / z[:, 1], [0.025, 0.975]).tolist(),
        }
    print(out["summary"])
    (OUT / "players.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
