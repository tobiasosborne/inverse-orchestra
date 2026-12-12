"""Differentiable offline mixer. Inputs are tracks, never the reference master.
All state, including the performance-independent room seed, is serializable.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SR = 48000
CH = [
    "fader_db",
    "pan",
    "width",
    "trim_db",
    "drive",
    "saturation",
    "cabinet",
    "mic_blend",
    "mic_delay_samples",
    "bleed",
    "low_db",
    "body_db",
    "edge_db",
    "air_db",
    "gate",
    "compressor",
    "threshold_db",
    "room_send",
    "echo_send",
]
BUS = [
    "instruments_comp",
    "rhythm_comp",
    "room_size",
    "echo_feedback",
    "master_db",
    "glue",
    "tape",
    "limiter",
]
# Controls are mapped to bounded ranges, with physical units in the state file.
DEFAULT = np.array(
    [0, 0, 1, 0, 1.3, 0.07, 0, 0.026, 31, 0.005, 0, 0, 0, 0, 0.025, 0.10, -19, 0.035, 0.01],
    dtype="f",
)
LOW = np.array(
    [-18, -0.9, 0.2, -12, 0.2, 0, 0, 0, 4, 0, -12, -12, -12, -12, 0, 0, -42, 0, 0], dtype="f"
)
HIGH = np.array(
    [12, 0.9, 1.7, 12, 22, 0.95, 1, 0.6, 144, 0.08, 12, 12, 12, 12, 0.9, 0.88, -6, 0.65, 0.45],
    dtype="f",
)
BDEFAULT = [0.06, 0.08, 0.42, 0.25, 0, 0.05, 0.1, 0.08]
BLOW = [0, 0, 0, 0, -9, 0, 0, 0]
BHIGH = [0.8, 0.8, 1, 0.65, 9, 0.7, 1, 1]


def db(v):
    return torch.exp(v * (math.log(10) / 20))


def linked(x):
    """Stereo detector with 5 ms RMS blocks and a short decay."""
    n = x.shape[-1]
    chunks = F.pad(x, (0, (-n) % 240)).view(*x.shape[:-1], -1, 240)
    energy = chunks.square().mean((1, 3))
    # Causal finite exponential smoothing, then interpolate gain control.
    w = torch.arange(16, device=x.device).float().flip(0)
    w = torch.exp(-w / 4)
    sm = F.conv1d(F.pad(energy[:, None], (15, 0)), (w / w.sum())[None, None])
    return (0.65 * sm + 0.35 * energy[:, None] + 1.0e-10).sqrt()


def up(x, n):
    return F.interpolate(x, size=n, mode="linear", align_corners=False)


def dynamic_gain(level, threshold, ratio):
    # Smooth-knee compression in linear amplitude. Ratio is a fraction of
    # excess level removed above threshold, so 0.75 corresponds to 4:1.
    return torch.exp(-0.25 * ratio * torch.log1p((level / threshold) ** 4))


def prepare(n, device):
    size = 1 << (n + SR - 1).bit_length()
    f = torch.fft.rfftfreq(size, d=1 / SR, device=device)
    log2 = torch.log2(f.clamp(min=20))
    bands = torch.stack(
        [
            torch.sigmoid((7.5 - log2) * 3.2),
            torch.exp(-0.5 * ((log2 - 9.15) / 0.90) ** 2),
            torch.exp(-0.5 * ((log2 - 11.45) / 0.85) ** 2),
            torch.sigmoid((log2 - 12.65) * 3.3),
        ]
    )
    cab = (1 / (1 + (f / 5250) ** 6)) ** 0.5 * (1 / (1 + (75 / f.clamp(min=1)) ** 4)) ** 0.5
    # Two synthetic spaces with short early reflections and diffuse decays.
    gen = torch.Generator(device="cpu").manual_seed(971)
    ir = torch.randn(2, 2, SR, generator=gen).to(device)
    t = torch.arange(SR, device=device) / SR
    ir *= torch.exp(-t[None, None] / torch.tensor([0.069, 0.18], device=device)[:, None, None]) * (
        t > 0.018
    )
    ir = ir / ir.norm(dim=-1, keepdim=True)
    for k, j in enumerate((563, 793, 1181, 1703)):
        ir[:, k % 2, j] += 0.36 * (-1) ** k
    room = torch.fft.rfft(ir, n=size) / (1 + (f / 6200) ** 2)
    echo = torch.zeros(3, 2, SR, device=device)
    for j in range(3):
        for c in range(2):
            echo[j, c, round(SR * (0.104 + 0.033 * c) * (j + 1))] = 1.0
    return size, bands, cab, room, torch.fft.rfft(echo, n=size) / (1 + (f / 4200) ** 2)


class Console(nn.Module):
    def __init__(self, names, device, cfg=None):
        super().__init__()
        self.names = names
        a = np.broadcast_to(DEFAULT, (len(names), len(CH))).copy()
        for i, k in enumerate(names):
            if k == "Guitar":
                a[i, 4:7] = [3.0, 0.22, 0.21]
            if k == "Bass":
                a[i, 4:7] = [1.8, 0.10, 0.08]
        rhythm = ["Bass", "Kick", "Snare + toms", "Cymbals", "Low strings", "Percussion"]
        self.groups = torch.tensor([int(k in rhythm) for k in names], device=device)
        self.lo = torch.as_tensor(LOW, device=device)
        self.hi = torch.as_tensor(HIGH, device=device)
        self.blo = torch.tensor(BLOW, device=device, dtype=torch.float32)
        self.bhi = torch.tensor(BHIGH, device=device, dtype=torch.float32)
        self.channel = nn.Parameter(torch.tensor(a, device=device))
        self.bus = nn.Parameter(torch.tensor(BDEFAULT, device=device, dtype=torch.float32))
        self.scales = torch.tensor(
            [5, 0.4, 0.4, 4, 3, 0.25, 0.35, 0.27, 20, 0.02, 6, 6, 6, 6, 0.25, 0.32, 9, 0.16, 0.13],
            device=device,
        )
        self.bus_scale = torch.tensor([0.3, 0.3, 0.4, 0.25, 4, 0.28, 0.35, 0.35], device=device)
        self.state = {}
        if cfg is not None:
            with torch.no_grad():
                for j, label in enumerate(names):
                    self.channel[j] = torch.tensor(
                        [cfg["channels"][label][k] for k in CH], device=device
                    )
                self.bus.copy_(torch.tensor([cfg["bus"][k] for k in BUS], device=device))

    def export(self):
        return {
            "channels": {
                name: dict(zip(CH, row))
                for name, row in zip(self.names, self.channel.detach().tolist())
            },
            "bus": dict(zip(BUS, self.bus.detach().tolist())),
        }

    @torch.no_grad()
    def clamp(self):
        self.channel.clamp_(self.lo, self.hi)
        self.bus.clamp_(self.blo, self.bhi)

    def forward(self, x, simple=False, stems=False):
        n = x.shape[-1]
        a = self.channel
        b = self.bus
        # The same saturating amplifier sees all notes on a channel.
        if not simple:
            if n not in self.state:
                self.state[n] = prepare(n, x.device)
            size, bands, cab, room, echo = self.state[n]
            trimmed = x * db(a[:, 3, None, None])
            drive = a[:, 4, None, None]
            amp = torch.tanh(trimmed * drive) / drive
            x = trimmed + (amp - trimmed) * a[:, 5, None, None]
            # Cabinet, short two-mic comb, neighboring mic bleed and preamp.
            eq = db(a[:, 10:14] @ bands)
            response = eq * (1 + (cab[None] - 1) * a[:, 6, None])
            x = torch.fft.irfft(torch.fft.rfft(x, n=size) * response[:, None], n=size)[..., :n]
            # Fractional delay using a causal interpolator. Never wrap tails.
            delay = a[:, 8]
            ii = delay.floor().long()
            frac = (delay - ii.float())[:, None, None]
            r = 145 + torch.arange(n, device=x.device)[None, :] - ii[:, None]
            padded = F.pad(x, (145, 0))
            tap = (
                padded.gather(2, r[:, None].expand(-1, 2, -1)) * (1 - frac)
                + padded.gather(2, (r[:, None] - 1).expand(-1, 2, -1)) * frac
            )
            x = x + (tap - x) * a[:, 7, None, None]
            x = x + a[:, 9, None, None] * (x.sum(0, keepdim=True) - x) / max(1, len(a) - 1)
            level = linked(x)
            gate = 1 - a[:, 14, None, None] * torch.sigmoid((0.009 - level) * 260)
            comp = dynamic_gain(level, db(a[:, 16, None, None]), a[:, 15, None, None])
            x = x * up(gate * comp, n)
        mono = x.mean(1, keepdim=True)
        width = a[:, 2, None, None] if not simple else 1.0
        x = mono + (x - mono) * width
        gains = torch.stack([1 - a[:, 1], 1 + a[:, 1]], 1).sqrt() * db(a[:, 0, None])
        x = x * gains[:, :, None]
        if simple:
            return x if stems else x.sum(0)
        # Parallel post-fader sends, independent stereo room and delay returns.
        sends = (a[:, 17:19].T @ x.reshape(len(a), -1)).view(2, 2, n)
        r = room[0] + b[2] * (room[1] - room[0])
        e = echo[0] + b[3] * echo[1] + b[3].square() * echo[2]
        wet = torch.fft.irfft(torch.fft.rfft(sends, n=size) * torch.stack([r, e]), n=size)[..., :n]
        groups = torch.stack([x[self.groups == j].sum(0) for j in (0, 1)])
        gg = up(dynamic_gain(linked(groups), 0.16, b[:2, None, None]), n)
        dry = x * gg[self.groups]
        # All parts share a linked stereo master detector and tape transfer.
        tracks = torch.cat([dry, wet], 0) * db(b[4])
        total = tracks.sum(0, keepdim=True)
        mg = up(dynamic_gain(linked(total), 0.21, b[5]), n)
        t = total * mg
        tape = t + b[6] * (torch.tanh(t * 1.65) / 1.65 - t)
        output = tape + b[7] * (torch.tanh(tape) - tape)
        if not stems:
            return output[0]
        # Exact post-master additive contributions for auditioning a frozen mix.
        scale = torch.where(
            t.abs() > 1.0e-6, output / torch.where(t.abs() > 1.0e-6, t, torch.ones_like(t)), 1.0
        )
        return tracks * mg * scale
