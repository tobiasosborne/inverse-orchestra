"""Note-restricted stereo oscillator bank and literal waveform feedback.
Each partial is a sinusoid multiplied by a Hann grain. Its FFT is evaluated
analytically with small support. The renderer never receives the target.
"""

from __future__ import annotations

import math
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from orchestra.parts import PERC

from .analysis import FPS, OUT
from .instruments import H, f0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WIN = 4096
HOP = 1024
BLOCK = HOP * 1024
OVER = HOP * 8
STEPS = 18
SEED = 19611


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype, device=DEVICE)


def atoms(perf, version, lo, length):
    """Sparse note-to-partial schedule for a block, including attack and room tails."""
    sr = int(perf["sr"])
    notes = perf[version]
    tuned = version != "initial"
    model = perf["model" if tuned else "base_model"]
    c = float(perf["tuning"]) if tuned else 0
    release = float(perf["tau"]) / FPS
    room = release if tuned else 0.10
    last = 4 * room
    nframes = math.ceil(length / HOP) + 3
    frame_time = (lo + (np.arange(nframes) - 1) * HOP) / sr
    ids = np.flatnonzero((notes[:, 0] <= frame_time[-1]) & (notes[:, 1] + last >= frame_time[0]))
    start, stop, pitch, k, amount, roll, _noid = notes[ids].T
    # Independent deterministic player parameters, consistent across blocks.
    rng = np.random.default_rng(SEED)
    phase = rng.random((len(notes), 4))[ids]
    a = np.searchsorted(frame_time, start)
    b = np.searchsorted(frame_time, stop + last)
    count = b - a
    j = np.repeat(np.arange(len(ids)), count)
    fr = np.arange(len(j)) + np.repeat(a - np.cumsum(count) + count, count)
    t = frame_time[fr]
    age = t - start[j]
    decay = np.maximum(0, t - stop[j])
    key = pitch[j].astype(int)
    section = k[j].astype(int)
    string = (section >= 8) & (section <= 11)
    voice = (section == 12) | (section == 13)
    drum = section == PERC
    pluck = (section == 7) | (section == 14) | (section == 15)
    env = np.interp(t * FPS, np.arange(len(perf["level"])), perf["level"])
    att = np.where(pluck | drum, 0.003, np.where(string | voice, 0.039, 0.020))
    attack = 0.3 + 0.7 * (1 - np.exp(-age / att))
    amp = amount[j] * env * attack * np.exp(-decay / room)
    amp *= np.exp(-age * pluck * 1.45 - drum * age * 6)
    amp *= np.where(roll[j] > 0.5, 1 + 0.28 * np.sin(age * 125), 1.0)
    # Interpolate velocity layers and attack vs sustain. Level and register
    # remain tied to each note, even in the unconducted first pass.
    vel = (
        0.77
        + np.log(np.maximum(env, 1e-8) / max(1e-6, np.percentile(perf["level"], 65))) * 0.44
        + amount[j] * 0.7
    ).clip(0, 1.999)
    vi = vel.astype(int)
    frac = (vel - vi)[:, None, None]
    shape = (1 - frac) * model[section, key, vi] + frac * model[section, key, vi + 1]
    trans = np.exp(-age / 0.085)[:, None]
    timbre = trans * shape[:, 0] + (1 - trans) * shape[:, 1]
    # Breath, vibrato and ensemble fluctuations. No input phase is used.
    vib = (0.002 + string * 0.003 + voice * 0.009) * (1 - np.exp(-age / 0.24))
    rate = 4.4 + 1.6 * phase[j, 1]
    f = f0(key) * 2 ** (c / 1200)
    cycles = (
        age * f
        + phase[j, 0]
        - vib * f * np.cos(2 * np.pi * (rate * age + phase[j, 2])) / (2 * np.pi * rate)
    )
    h = np.arange(1, H + 1)
    hz = f[:, None] * h
    angles = 2 * np.pi * (cycles[:, None] * h + phase[j, 3, None] * h**1.25)
    if np.any(drum):
        hz[drum] = np.geomspace(46, min(13300, sr * 0.45), H)
        timbre[drum] = 1 / np.sqrt(H)
        angles[drum] = 2 * np.pi * np.mod(np.sin(angles[drum]) * 23719, 1)
    # Detuning from a nominal integer harmonic remains constrained by the
    # time bandwidth of these grains. Retain the first five partials always.
    valid = (hz < sr * 0.466) & ((timbre > 0.007) | (h[None, :] <= 5))
    jj, hh = np.where(valid)
    freqs = hz[jj, hh]
    phase0 = angles[jj, hh]
    drift = np.sin(2 * np.pi * (age[jj] * (1.4 + 0.12 * hh) + phase[j[jj], 1] + hh * 0.43))
    angle = phase0 + 0.18 * drift
    pan = perf["pan"][section[jj]] if tuned else np.zeros(len(jj))
    spread = (0.12 + 0.32 * string[jj] + 0.10 * voice[jj] + 0.28 * (decay[jj] > 0)) * drift
    stereo_angle = np.column_stack([angle - spread, angle + spread])
    left_right = np.sqrt(np.column_stack([1 - pan, 1 + pan]))
    magnitude = np.sqrt(2) * amp[jj] * timbre[jj, hh] * (1 + 0.09 * drift)
    phasor = left_right * magnitude[:, None] * np.exp(1j * stereo_angle)
    # Every partial has a strict cap. The optimizer cannot add background
    # PCM, change the note grid, or use arbitrary frequencies.
    cap = np.sqrt(2) * amp[jj] * (3.2 * timbre[jj, hh] + 0.06)
    return {
        "nframes": nframes,
        "index": fr[jj].astype(np.int32),
        "hz": freqs.astype("f"),
        "initial": phasor.astype("complex64"),
        "cap": cap.astype("f"),
        "note": ids[j[jj]].astype(np.int32),
    }


class Synth:
    def __init__(self, layout, sr, length):
        self.length = length
        self.nf = layout["nframes"]
        freq = tensor(layout["hz"]) * (WIN / sr)
        bins = freq.round().long()[:, None] + torch.arange(-4, 5, device=DEVICE)
        diff = bins - freq[:, None]
        # Shifted sinc sum for midpoint-centred periodic Hann basis. An
        # inner-bin cosine of peak amplitude one contributes N/4 at its bin.
        window = torch.sinc(diff) + 0.5 * (torch.sinc(diff + 1) + torch.sinc(diff - 1))
        self.w = window * ((WIN / 8) * (1 - 2 * (bins % 2))).float()
        self.w *= (bins > 0) & (bins < WIN // 2)
        self.ind = (
            bins.clamp(0, WIN // 2) + tensor(layout["index"], torch.long)[:, None] * (WIN // 2 + 1)
        ).flatten()
        self.cap = tensor(layout["cap"])[:, None]
        self.init = tensor(layout["initial"], torch.complex64)
        self.total = self.nf * (WIN // 2 + 1)
        # Diagonal preconditioner discounts densely overlapping harmonics.
        cnt = torch.zeros(self.total, device=DEVICE)
        cnt.index_add_(0, self.ind, (self.w / (WIN / 8)).square().flatten())
        support = (cnt[self.ind].view(-1, 9) * (self.w / (WIN / 8)).square()).sum(1) / 1.5
        self.eta = (1 / (HOP * support.clamp(min=1.0).sqrt()))[:, None]

    def render(self, z):
        spectrum = torch.zeros((self.total, 2), dtype=torch.complex64, device=DEVICE)
        spectrum.index_add_(0, self.ind, (z[:, None, :] * self.w[:, :, None]).reshape(-1, 2))
        frames = torch.fft.irfft(spectrum.view(self.nf, WIN // 2 + 1, 2).permute(2, 0, 1), n=WIN)
        n = (self.nf - 1) * HOP + WIN
        audio = F.fold(frames.transpose(1, 2), (1, n), (1, WIN), stride=(1, HOP))
        return audio.reshape(2, n)[:, 3 * HOP : 3 * HOP + self.length]

    def project(self, z):
        return z * (self.cap / z.abs().clamp(min=1e-12)).clamp(max=1)


class Objective:
    """Time-domain normalized MSE plus normalized squared magnitude errors.
    A complex Fourier L2 alone would be a rescaling of the same sample MSE.
    """

    def __init__(self, x):
        self.x = x.contiguous()
        self.energy = x.square().sum().clamp(min=1e-12)
        self.windows = [torch.hann_window(n, device=x.device) for n in (1024, 8192)]
        self.target = self.spectra(x)
        self.norm = [v.square().sum().clamp(min=1e-12) for v in self.target]

    def spectra(self, x):
        # A zero-padded block DFT and two short-time magnitude transforms.
        m = 1 << (x.shape[1] - 1).bit_length()
        return [torch.fft.rfft(x, n=m).abs()] + [
            torch.stft(
                x,
                len(w),
                len(w) // 2,
                window=w,
                center=True,
                pad_mode="constant",
                return_complex=True,
            ).abs()
            for w in self.windows
        ]

    def losses(self, y):
        time_error = (y - self.x).square().sum() / self.energy
        spectra = self.spectra(y)
        spectral = [
            (u - v).square().sum() / norm for u, v, norm in zip(spectra, self.target, self.norm)
        ]
        total = 0.55 * time_error + 0.10 * spectral[0] + 0.15 * spectral[1] + 0.20 * spectral[2]
        return torch.stack([total, time_error, *spectral])


def optimize(synth, objective, steps=STEPS, underlay=None):
    """Projected gradient proposals and backtracking on measured waveform loss."""
    z = (synth.init.detach() if underlay is None else torch.zeros_like(synth.init)).requires_grad_()

    def sound(weights):
        y = synth.render(weights)
        return y if underlay is None else y + underlay

    cost = objective.losses(sound(z))
    costs = [cost.detach().cpu().tolist()]
    rate = 1.0
    for _ in range(steps if z.numel() else 0):
        grad = torch.autograd.grad(cost[0] * objective.energy, z)[0]
        accepted = False
        for trial in range(8):
            candidate = synth.project(z.detach() - rate * synth.eta * grad).requires_grad_()
            new = objective.losses(sound(candidate))
            if bool(new[0] < cost[0]):
                cost, z = new, candidate
                costs.append(cost.detach().cpu().tolist())
                rate = min(2.4, rate * 1.18)
                accepted = True
                break
            rate *= 0.5
        if not accepted:
            break
    return z.detach(), costs


def block_test(i="4", length=16):
    torch.set_num_threads(3)
    perf = dict(np.load(OUT / i / "performance.npz"))
    sr = int(perf["sr"])
    x, _rate = sf.read(
        "data/mahler/" + i + ".mp3", frames=length * sr, dtype="float32", always_2d=True
    )
    t = time.monotonic()
    target = Objective(tensor(x.T.copy()))
    for stage in ["initial", "fixed", "edited"]:
        s = Synth(atoms(perf, stage, 0, len(x)), sr, len(x))
        print(stage, len(s.init), target.losses(s.render(s.init)).cpu().tolist(), flush=True)
    start = time.monotonic()
    z, c = optimize(s, target)
    print(
        "seconds",
        start - t,
        time.monotonic() - start,
        "peak memory",
        torch.cuda.max_memory_allocated() / 1e6,
    )
    print(np.round(c, 5))
    print("max", s.render(z).abs().max().item(), flush=True)
