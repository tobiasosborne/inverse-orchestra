"""The room, the microphone and the fader. All belong to the recording, not the player."""

from __future__ import annotations

import math

import torch
from torch import nn

from .dsp import convolve, db_to_amp, log_points, shape_spectrum
from .signal import SR, Signal
from .stage import Stage, register


@register("space", "room")
class Room(Stage):
    """Impulse response = direct sound + free early taps + noise decaying at its own rate per band."""

    needs = ("audio",)
    gives = ("audio",)
    scope = "recording"

    def __init__(self, seconds=1.2, early_ms=40.0, bands=8, channels=1, wet_db=-24.0, seed=7):
        super().__init__()
        n = int(seconds * SR)
        self.early = nn.Parameter(torch.zeros(channels, int(early_ms * SR / 1000)))
        self.usual = float(wet_db)
        self.level = nn.Parameter(torch.full((channels, bands), self.usual))
        self.decay = nn.Parameter(torch.linspace(math.log(0.9), math.log(0.35), bands))
        self.delay = nn.Parameter(torch.tensor(math.log(0.015)))
        white = torch.randn(channels, n, generator=torch.Generator().manual_seed(seed))
        f = torch.log2(torch.fft.rfftfreq(n, 1 / SR).clamp_min(20.0))
        edges = torch.linspace(math.log2(90), math.log2(9000), bands)
        width = edges[1] - edges[0]
        masks = (1 - (f[None] - edges[:, None]).abs() / width).clamp(0, 1)
        masks[0][f < edges[0]] = 1
        masks[-1][f > edges[-1]] = 1
        split = torch.fft.irfft(torch.fft.rfft(white)[:, None] * masks, n)
        self.register_buffer("split", split / split.square().sum(-1, keepdim=True).sqrt(), False)
        self.register_buffer("t", torch.arange(n) / SR, False)

    def prior(self):
        louder = (self.level - self.usual).clamp_min(0) / 10
        return 0.05 * (louder.square().mean() + 10 * self.early.square().sum())

    def response(self):
        rt = self.decay.exp()[:, None]
        tail = (
            self.split
            * torch.exp(-6.9078 * self.t / rt)
            * torch.sigmoid((self.t - self.delay.exp()) / 0.002)
        )
        tail = (tail * db_to_amp(self.level)[..., None] * (SR * 0.02) ** 0.5).sum(1)
        ir = tail.clone()
        ir[:, : self.early.shape[1]] = ir[:, : self.early.shape[1]] + self.early
        direct = torch.zeros_like(ir)
        direct[:, 0] = 1
        return direct + ir

    def forward(self, s: Signal) -> Signal:
        return s.with_(audio=convolve(s.audio, self.response()[None].to(s.audio.dtype)))


@register("space", "mic")
class Mic(Stage):
    """Gain, a smooth tone curve, and optional panning from mono to stereo."""

    needs = ("audio",)
    gives = ("audio",)
    scope = "recording"

    def __init__(self, points=16, channels=1):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(()))
        self.curve = nn.Parameter(torch.zeros(points))
        self.pan = nn.Parameter(torch.zeros(())) if channels == 2 else None
        self.register_buffer("hz", log_points(points), False)

    def prior(self):
        bend = self.curve.diff(n=2) / 6
        return 0.05 * (
            bend.square().mean() + (self.curve / 12).square().mean() + (self.gain / 6) ** 2
        )

    def forward(self, s: Signal) -> Signal:
        x = shape_spectrum(s.audio, self.gain + self.curve - self.curve.mean(), self.hz)
        if self.pan is not None:
            a = (torch.tanh(self.pan) + 1) * math.pi / 4
            sides = torch.stack([torch.cos(a), torch.sin(a)])
            x = x * sides[None, :, None]
        return s.with_(audio=x)
