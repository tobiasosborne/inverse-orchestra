"""Estimate shared harmonic envelopes for attack and sustain, from independent instruments."""

from pathlib import Path

import fluidsynth
import numpy as np
from scipy.fft import rfft

from experiments.fetch import FLUID, TIM
from experiments.players import sources
from orchestra.parts import PARTS, PERC

H = 40
K = len(PARTS)
SR = 24000
MODEL = Path("runs/inverse/instruments.npz")


def f0(p):
    return 440.0 * np.exp2((np.asarray(p) - 69) / 12.0)


def harmonic_profile(x, p, sr):
    n = 8192
    x = x[: int(0.60 * sr)]
    # For short real attacks estimate each profile only in the available support.
    profiles = []
    for a, b in [(0, 0.105), (0.115, 0.47)]:
        lo, hi = int(a * sr), min(len(x), int(b * sr))
        if hi - lo < min(0.075 * sr, 0.55 * len(x)):
            lo, hi = 0, len(x)
        if hi - lo > n:
            hi = lo + n
        v = x[lo:hi].astype(float)
        mag = np.abs(rfft(v * np.hanning(len(v)), n=n))
        center = f0(p) * np.arange(1, H + 1)
        radius = np.minimum(0.39 * f0(p), np.maximum(12, center * 0.022))
        left = np.rint((center - radius) * n / sr).astype(int).clip(0, n // 2)
        right = np.rint((center + radius) * n / sr).astype(int).clip(0, n // 2)
        peak = np.array([mag[i : j + 1].max() if i < n // 2 else 0 for i, j in zip(left, right)])
        peak[center > 0.46 * sr] = 0
        profiles.append(peak / max(np.linalg.norm(peak), 1e-8))
    return np.array(profiles)


def examples():
    # GM is used as independent training material, never mixed into the result.
    rows = []
    for font in (TIM, FLUID):
        fs = fluidsynth.Synth(
            gain=0.48,
            samplerate=float(SR),
            **{"synth.reverb.active": False, "synth.chorus.active": False},
        )
        bank = fs.sfload(str(font))
        if bank < 0:
            raise FileNotFoundError(font)
        for k, part in enumerate(PARTS):
            if k == PERC:
                continue
            fs.program_select(0, bank, 0, part.gm)
            for p in range(part.low, part.high + 1):
                for v in (48, 86, 116):
                    fs.all_sounds_off(0)
                    fs.get_samples(512)
                    fs.noteon(0, p, v)
                    x = fs.get_samples(int(0.52 * SR)).reshape(-1, 2).mean(1) / 32768.0
                    fs.noteoff(0, p)
                    if np.sqrt(np.mean(x * x)) < 1e-4:
                        continue
                    rows.append((k, p, v, 1.0, harmonic_profile(x, p, SR)))
        fs.delete()
        print(font, len(rows), flush=True)
    for k, sounds in sources().items():
        for p, trust, x in sounds:
            rows.append((k, p, 82, 2.4 * trust, harmonic_profile(x, p, 16000)))
    return rows


def train():
    rows = examples()
    k, p, v, w = np.array([r[:4] for r in rows]).T
    target = np.array([r[4] for r in rows])
    result = np.zeros((K, 128, 3, 2, H), np.float32)
    # Kernel regression on pitch, velocity and articulation phase. Estimate in
    # compressed amplitude so a few very loud partials cannot dominate the fit.
    for j in range(K):
        if j == PERC:
            continue
        use = k == j
        pitch = p[use]
        anchors = np.arange(128).clip(pitch.min(), pitch.max())
        reg = np.exp(-0.5 * ((anchors[:, None] - pitch[None]) / 2.3) ** 2)
        for vi, vel in enumerate([48, 86, 116]):
            weights = reg * w[use][None] * np.exp(-0.5 * ((vel - v[use][None]) / 28) ** 2)
            weights /= weights.sum(1, keepdims=True).clip(min=1e-12)
            pred = np.einsum("np,pah->nah", weights, target[use] ** 0.55, optimize=True) ** (
                1 / 0.55
            )
            pred[:, :, 0] = np.maximum(pred[:, :, 0], 0.045)
            pred *= ((f0(np.arange(128))[:, None] * np.arange(1, H + 1)) < 11200)[:, None, :]
            pred /= np.linalg.norm(pred, axis=2, keepdims=True).clip(min=1e-8)
            result[j, :, vi] = pred
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(MODEL, envelopes=result, records=np.bincount(k.astype(int), minlength=K))
    print(MODEL, len(rows), result.shape, flush=True)


if __name__ == "__main__":
    train()
