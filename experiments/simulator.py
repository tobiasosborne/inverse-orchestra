"""Small pitch-conditioned attack classifier, synthetic training only.
The background, room, dynamics and pitch are matched inside each pair.
"""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from orchestra.parts import NTRAIN

from .bank import BANK, PRE, SIZE, SR
from .bounds import CACHE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASES = ["one", "two", "noise", "room"]
SEED = 36541
BATCH = 192
STEPS = 550
NADAPT = 18


def setup(seed):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")


def rnd(*s):
    return torch.rand(*s, device=DEVICE)


def pick(n, *s):
    return torch.randint(n, s, device=DEVICE)


def unit(x):
    return x / (x.square().mean(1, keepdim=True) + 1e-10).sqrt()


class Simulator:
    def __init__(self):
        bank = np.load(BANK)
        self.samples = torch.tensor(bank["x"], device=DEVICE)
        table = np.full((2, NTRAIN, 128, 3), -1, dtype=np.int64)
        for i, (font, k, p, v) in enumerate(bank["key"]):
            table[font, k, p, [44, 80, 112].index(v)] = i
        # Fallback to the first bank at keys absent from the second.
        table[1] = np.where(table[1] < 0, table[0], table[1])
        self.table = torch.tensor(table, device=DEVICE)
        self.allowed = (self.table[0, :, :, 0] >= 0).T.contiguous()
        self.pitches = torch.where(self.allowed.sum(1) >= 2)[0]
        self.key = torch.tensor(bank["key"], device=DEVICE)
        self.grid = torch.arange(SIZE, device=DEVICE).float()[None]
        self.freq = (torch.fft.rfftfreq(SIZE, device=DEVICE) * SR).clamp(min=60)
        # 6 time frames, 16 harmonics, +/- detuning tolerance and flanks.
        self.windows = (
            torch.arange(2048, device=DEVICE)[None]
            + torch.tensor([0, 1056, 1856, 2784, 4208, 6048], device=DEVICE)[:, None]
        )
        self.hann = torch.hann_window(2048, device=DEVICE)
        midi = torch.arange(128, device=DEVICE).float()
        f = 440 * 2 ** ((midi - 69) / 12)
        h = torch.arange(1, 17, device=DEVICE)
        hz = f[:, None] * h
        off = torch.minimum(0.34 * f[:, None], torch.maximum(hz * 0.036, torch.full_like(hz, 15.0)))
        side = torch.tensor([-1.0, -0.37, 0.0, 0.37, 1.0], device=DEVICE)
        self.bins = (
            ((hz[:, :, None] + off[:, :, None] * side) * 2048 / SR)
            .round()
            .long()
            .clamp(0, 1024)
            .flatten(1)
        )
        self.visible = hz < 7800
        self.pitch_embed = torch.exp(
            -0.5 * ((midi[:, None] - torch.arange(20, 111, 5, device=DEVICE)[None]) / 5) ** 2
        )

    def featurize(self, x, p):
        x = unit(x)
        mag = torch.fft.rfft(x[:, self.windows] * self.hann).abs()
        h = mag.gather(2, self.bins[p, None].expand(-1, 6, -1)).view(len(p), 6, 16, 5)
        center = h[:, :, :, 1:4].amax(-1)
        flank = 0.5 * (h[:, :, :, 0] + h[:, :, :, -1])
        env = torch.log1p(center) * self.visible[p, None]
        peak = (env - torch.log1p(flank)) * self.visible[p, None]
        change = env[:, 1:] - env[:, :1]
        return torch.cat(
            [env.flatten(1), peak.flatten(1), change.flatten(1), self.pitch_embed[p]], 1
        )

    def patches(self, audio, meta):
        loc = torch.as_tensor(np.round(meta[:, 0] * SR).astype(np.int64), device=DEVICE)
        pitches = torch.as_tensor(meta[:, 2].astype(np.int64), device=DEVICE)
        audio = F.pad(audio, (PRE, SIZE))
        features = []
        for start in range(0, len(meta), 512):
            sel = slice(start, start + 512)
            x = audio[(loc[sel, None] + self.grid.long()).clamp(max=len(audio) - 1)]
            features.append(self.featurize(x, pitches[sel]))
        return torch.cat(features), pitches

    def synth(self, condition, batch=BATCH, background=None):
        half = batch // 2
        # Two different legal instrument labels under a common pitch. No label
        # can win simply by learning the sampled register of the training set.
        pp = self.pitches[pick(len(self.pitches), half)]
        which = (rnd(half, NTRAIN) + self.allowed[pp]).topk(2).indices
        p = pp.repeat(2)
        k = which.T.flatten()
        font = pick(2, half).repeat(2)
        if condition in ("one", "tim_paired"):
            font.zero_()
        if condition == "fluid_paired":
            font.fill_(1)
        vel = pick(3, half).repeat(2)
        idx = self.table[font, k, p, vel]
        # Randomize microtiming, tuning and duration. All paired nuisance
        # variables except the instrument are identical.
        t = self.grid - PRE - (rnd(half, 1) - 0.5) * 640
        src = (t * (1 + 0.015 * (rnd(half, 1) - 0.5))).clamp(0, SIZE - 2).repeat(2, 1)
        lo = src.long()
        x = self.samples[idx[:, None], lo]
        x = x + (src - lo) * (self.samples[idx[:, None], lo + 1] - x)
        gate = ((t >= 0) * ((2300 + 5300 * rnd(half, 1) - t) / 450).clamp(0, 1)).repeat(2, 1)
        x = unit(x * gate)
        # Match acoustic interference across each pair.
        if background is None:
            ids = pick(len(self.samples), half, 4)
            if condition == "one":
                first = self.key[ids]
                ids = self.table[0, first[:, :, 1], first[:, :, 2], pick(3, half, 4)]
            if condition in ("tim_paired", "fluid_paired"):
                first = self.key[ids]
                velocity = (first[:, :, 3] > 44).long() + (first[:, :, 3] > 80).long()
                ids = self.table[
                    int(condition == "fluid_paired"), first[:, :, 1], first[:, :, 2], velocity
                ]
            offsets = pick(SIZE, half, 4, 1)
            mask = self.samples[ids[:, :, None], (self.grid.long() + offsets) % SIZE]
            bg = (mask * (rnd(half, 4, 1) ** 2)).sum(1)
        else:
            start = pick(len(background) - SIZE + 1, half, 1)
            bg = background[start + self.grid.long()]
        ratio = 10 ** ((rnd(half, 1) * 18 - 9) / 20)
        white = torch.randn(half, SIZE, device=DEVICE)
        hiss = 10 ** (-(rnd(half, 1) * 28 + 8) / 20)
        if condition == "room":
            # Variable spectral tilt, early suppression, diffuse exponential tail.
            tilt = (self.freq[None] / 500) ** (0.85 * (rnd(half, 1) - 0.5))
            ir = torch.randn(half, SIZE, device=DEVICE) * torch.exp(
                -self.grid / (380 + 2100 * rnd(half, 1))
            )
            ir[:, :105] = 0
            ir = ir / ir.norm(dim=1, keepdim=True) * (0.15 + 0.95 * rnd(half, 1))
            ir[:, 0] = 1.0
            filt = torch.fft.rfft(ir) * tilt
            x = unit(torch.fft.irfft(torch.fft.rfft(x) * filt.repeat(2, 1)))
        if condition in ("noise", "room"):
            # Spectral slope covers broadband hiss through pink noise.
            color = (self.freq[None] / 500) ** (-0.6 * rnd(half, 1))
            white = unit(torch.fft.irfft(torch.fft.rfft(white) * color))
            noise = white * hiss
        else:
            noise = 0.0
        mix = x + (unit(bg) * ratio + noise).repeat(2, 1)
        return self.featurize(mix, p), p, k


def model():
    return nn.Sequential(
        nn.Linear(291, 192),
        nn.LayerNorm(192),
        nn.SiLU(),
        nn.Dropout(0.16),
        nn.Linear(192, 96),
        nn.SiLU(),
        nn.Linear(96, NTRAIN),
    ).to(DEVICE)


def fit(sim, net, condition, steps, background=None, lr=0.002, seed=SEED):
    torch.manual_seed(seed)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.025)
    losses = []
    for step in range(steps):
        x, p, k = sim.synth(condition, background=background)
        logit = net(x).masked_fill(~sim.allowed[p], -1.0e4)
        loss = F.cross_entropy(logit, k)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.detach())
    return float(torch.stack(losses[-50:]).mean())


def adapt(sim, net, background, steps=NADAPT):
    net = copy.deepcopy(net)
    fit(sim, net, "room", steps, background=background, lr=0.00045, seed=SEED + 72)
    return net.eval()


def train():
    setup(SEED)
    sim = Simulator()
    for name in BASES:
        start = time.monotonic()
        setup(SEED)
        net = model()
        loss = fit(sim, net, name, STEPS)
        torch.save(net.state_dict(), CACHE / f"{name}.pt")
        print(name, round(time.monotonic() - start, 2), loss, flush=True)


if __name__ == "__main__":
    train()
