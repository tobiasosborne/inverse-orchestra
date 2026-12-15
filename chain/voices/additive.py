"""The repository's own instrument model with gradients: excitation times fixed resonances, plus noise.

log amplitude of partial k = excitation(k; pitch, level) + resonance(k * f0)

The resonance depends on frequency in Hz, so it stays put as the pitch moves, as a body or bore does.
`voice/additive` starts flat and is fitted to one player. `voice/bank` plays the fitted Iowa bank.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..dsp import amp_to_db, db_to_amp, harmonics, interp, log_points, noise
from ..signal import SR, Signal, hz_to_midi
from ..stage import Stage, register


def unit_power(amps, f0):
    """Scale peak amplitudes so the audible partials together have RMS 1."""
    k = torch.arange(1, amps.shape[-1] + 1, device=amps.device)
    audible = torch.sigmoid((0.47 * SR - f0[..., None] * k) / 120)
    power = (amps * audible).square().sum(-1, keepdim=True) / 2
    return amps / (power + 1e-12).sqrt()


@register("voice", "additive")
class Additive(Stage):
    needs = ("f0", "loudness")
    gives = ("audio",)
    scope = "player"

    def __init__(self, partials=80, points=48, bands=24, seed=None):
        super().__init__()
        k = torch.arange(1, partials + 1).float()
        self.seed = seed
        # Excitation is a quadratic in (pitch, level), one set of coefficients per partial.
        start = torch.zeros(6, partials)
        start[0] = -1.0 * torch.log(k) * 8.7  # about -6 dB per octave
        self.excitation = nn.Parameter(start / 10)
        self.resonance = nn.Parameter(torch.zeros(points))
        self.breath = nn.Parameter(torch.cat([torch.full((1, bands), -4.5), torch.zeros(1, bands)]))
        self.register_buffer("hz", log_points(points), False)
        self.register_buffer("k", k, False)

    def prior(self):
        bend = self.resonance.diff(n=2)
        across = self.excitation.diff(n=2, dim=1)
        slopes = self.excitation[1:]
        return 0.02 * (bend.square().mean() + across.square().mean() + slopes.square().mean())

    def partials(self, f0, loudness):
        p = ((hz_to_midi(f0) - 66) / 12)[..., None]
        v = ((loudness + 26) / 12).clamp(-3, 2)[..., None]
        basis = torch.cat([torch.ones_like(p), p, v, p * p, p * v, v * v], -1)
        shape = 10 * basis @ self.excitation
        freq = (f0[..., None] * self.k).clamp(20, SR / 2)
        return shape + interp(torch.log(freq), torch.log(self.hz), 10 * self.resonance)

    def forward(self, s: Signal) -> Signal:
        level = db_to_amp(s.loudness)[..., None]
        amps = unit_power(db_to_amp(self.partials(s.f0, s.loudness)), s.f0) * level
        if s.voicing is not None:
            amps = amps * s.voicing[..., None]
        v = ((s.loudness + 26) / 12).clamp(-3, 2)[..., None]
        breath = db_to_amp(10 * (self.breath[0] + self.breath[1] * v)) * level
        x = harmonics(s.f0, amps) + noise(breath, self.seed)
        return s.with_(audio=x[:, None])


@register("voice", "bank")
class Bank(Stage):
    """The bank fitted to the Iowa samples (experiments/library), read by differentiable interpolation."""

    needs = ("f0", "loudness")
    gives = ("audio",)
    scope = "player"
    requires = ("runs/library/bank.npz",)

    def __init__(self, instrument="clarinet", path="runs/library/bank.npz", seed=None):
        super().__init__()
        self.seed = seed
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            i = meta["voices"].index(instrument.capitalize())
            shape, air = z["shape"][i, :, :, 1], z["noise"][i, :, :, 1]  # sustain phase
        edges = np.array([65, 260, 550, 1100, 2200, 4000, 6800, 10600])
        centres = torch.tensor(np.sqrt(edges[1:] * edges[:-1]), dtype=torch.float32)
        grid = torch.linspace(0, SR / 2, 65).clamp_min(1.0)
        spread = torch.tensor(air / np.sqrt(np.diff(edges) / (SR / 2)), dtype=torch.float32)
        self.register_buffer("shape", amp_to_db(torch.tensor(shape, dtype=torch.float32)), False)
        self.register_buffer("air", interp(torch.log(grid), torch.log(centres), spread), False)
        self.tilt = nn.Parameter(torch.zeros(()))  # dB per octave, the existing player setting
        self.breath = nn.Parameter(torch.zeros(()))

    def prior(self):
        return 0.02 * ((self.tilt / 3) ** 2 + (self.breath / 10) ** 2)

    def _grid(self, table, f0, loudness):
        p = hz_to_midi(f0).clamp(0, 126.99)
        v = ((loudness + 38) / 5).clamp(0, 3.99)  # five dynamic layers, soft to loud
        i, j = p.detach().floor().long(), v.detach().floor().long()
        a, b = (p - i)[..., None], (v - j)[..., None]
        return (table[i, j] * (1 - b) + table[i, j + 1] * b) * (1 - a) + (
            table[i + 1, j] * (1 - b) + table[i + 1, j + 1] * b
        ) * a

    def forward(self, s: Signal) -> Signal:
        level = db_to_amp(s.loudness)[..., None]
        shape = self._grid(self.shape, s.f0, s.loudness)
        k = torch.arange(1, shape.shape[-1] + 1, device=shape.device)
        amps = unit_power(db_to_amp(shape + self.tilt * torch.log2(k)), s.f0) * level
        if s.voicing is not None:
            amps = amps * s.voicing[..., None]
        air = self._grid(self.air, s.f0, s.loudness) * level * db_to_amp(self.breath)
        x = harmonics(s.f0, amps) + noise(air, self.seed)
        return s.with_(audio=x[:, None])
