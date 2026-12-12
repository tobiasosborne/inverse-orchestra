"""Reconstruct tracked partials using the performance phase and each player's envelope.

Quadrature demodulation confines each oscillator to a small bandwidth around
its moving centre. No broadband residual is mixed back in.
"""

import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import stft

from .audio import PARTIALS, SR


def oscillators(spec, n, model):
    lo = max(0, round(SR * n.a))
    hi = min(len(spec.samples), round(SR * n.b))
    t = np.arange(lo, hi) / SR
    y = spec.samples[lo:hi]
    hz = np.interp(t, spec.t, spec.lane(n.p)[0])
    theta = np.cumsum(hz) * (2 * np.pi / SR)
    output = np.zeros_like(y)
    profile = model["overtones"]
    scale = n.description["level"]
    for h in range(1, PARTIALS + 1):
        if h * hz.max() > 0.46 * SR:
            break
        carrier = np.exp(1j * theta * h)
        # Complex local least squares. Two moving averages give a triangular window.
        span = round(SR / max(18, h * hz.mean() * 0.009))
        envelope = 2 * y * carrier.conj()
        for _ in range(2):
            envelope = uniform_filter1d(envelope, span, mode="constant")
        level = max(0.008, profile[h - 1] ** 2) * scale
        # Shrink unidentifiable overtones towards the learned spectral envelope.
        reliability = 1.0 if n.description["mask"][h - 1] else 0.38
        trust = np.minimum(1, 4 * level / (abs(envelope) + 1e-8))
        output += (reliability + (1 - reliability) * trust) * (envelope * carrier).real
    output *= np.clip(np.minimum(t - n.a, n.b - t) / 0.012, 0, 1)
    return lo, hi, output


def fit(y, bank):
    """Hill-climb literal PCM and Fourier magnitude losses on the same samples."""

    def transform(x):
        return stft(x, SR, nperseg=1024, noverlap=512)[2]

    spectra = np.stack([transform(x) for x in bank])
    mag = abs(transform(y))
    norm = max(float(y @ y), 1e-8)
    snorm = max(float((mag**2).sum()), 1e-8)

    def evaluate(gains):
        residual = y - np.einsum("i,it->t", gains, bank)
        spectrum = abs(np.einsum("i,ift->ft", gains, spectra)) - mag
        time = float(residual @ residual) / norm
        freq = float((spectrum * spectrum).sum()) / snorm
        return {"pcm": time, "magnitude": freq, "total": time + freq, "gains": gains.tolist()}

    gain = np.ones(len(bank), np.float32)
    history = [evaluate(gain)]
    for step in (0.32, 0.16, 0.08, 0.04, 0.02, 0.01):
        for i in range(len(bank)):
            for sign in (-1, 1):
                q = gain.copy()
                q[i] += sign * step
                if q[i] < 0:
                    continue
                trial = evaluate(q)
                if trial["total"] < history[-1]["total"]:
                    history.append(trial)
                    gain = q
    return gain, history


def render(spec, notes, assignments, info, dest):
    dest.mkdir(exist_ok=True, parents=True)
    bank = np.zeros((len(info["parts"]), len(spec.samples)), np.float32)
    for j, k in assignments.items():
        a, b, x = oscillators(spec, notes[j], info["player_models"][k])
        bank[k, a:b] += x
    gains, history = fit(spec.samples, bank)
    bank *= gains[:, None]
    mix = bank.sum(axis=0)
    peak = max(1.0, np.max(abs(bank)), np.max(abs(mix)), np.max(abs(spec.samples - mix)))
    for k, name in enumerate(info["parts"]):
        sf.write(dest / (name.replace(" ", "-") + ".flac"), bank[k] / peak, SR, subtype="PCM_24")
    sf.write(dest / "Reconstruction.flac", mix / peak, SR, subtype="PCM_24")
    sf.write(dest / "Residual.flac", (spec.samples - mix) / peak, SR, subtype="PCM_24")
    info["resynthesis"] = {
        "analysis_rate": SR,
        "peak_divisor": float(peak),
        "loss_history": history,
    }
