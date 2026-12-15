"""Turn written notes into control curves, and let curves be adjusted to a take."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .signal import Signal, hz_to_midi, midi_to_hz, times
from .stage import Stage, register


@register("performer", "rules")
class Rules(Stage):
    """Attack, release, glide and vibrato rules. Smooth in every note time, pitch and level."""

    needs = ("notes",)
    gives = ("f0", "loudness", "voicing")
    scope = "player"

    def __init__(self, attack=0.030, release=0.050, glide=0.012, rate=5.5, cents=8.0, delay=0.25):
        super().__init__()

        def log(x):
            return nn.Parameter(torch.tensor(math.log(x)))

        self.attack, self.release, self.glide = log(attack), log(release), log(glide)
        self.rate, self.cents, self.delay = log(rate), log(cents), log(delay)
        self.sag = nn.Parameter(torch.tensor(0.0))  # dB per second along a held note

    def forward(self, s: Signal) -> Signal:
        n = s.notes
        t = times(s.frames, n.onset.device)[None, None]
        on, off = n.onset[..., None], n.offset[..., None]
        age = t - on
        rise = torch.sigmoid(4 * age / self.attack.exp())
        fall = torch.sigmoid(4 * (off - t) / self.release.exp())
        gate = rise * fall * n.mask[..., None]
        level = n.level[..., None] + self.sag * age.clamp_min(0)
        power = (gate.square() * 10 ** (level / 10)).sum(1)
        loudness = 10 * torch.log10(power + 1e-8)
        # Pitch follows whichever note is sounding, and stays on the nearest one in rests.
        distance = F.relu(on - t) + F.relu(t - off)
        tie = age.clamp_min(0) * 1e-3
        logits = -(distance + tie) / self.glide.exp() + torch.log(n.mask[..., None] + 1e-9)
        weight = torch.softmax(logits, 1)
        bloom = torch.sigmoid((age - self.delay.exp()) / 0.05)
        wobble = self.cents.exp() / 100 * bloom * torch.sin(2 * math.pi * self.rate.exp() * age)
        pitch = (weight * (n.pitch[..., None] + wobble)).sum(1)
        return s.with_(f0=midi_to_hz(pitch), loudness=loudness, voicing=gate.amax(1))


@register("performer", "curves")
class Curves(Stage):
    """Free corrections to pitch (cents) and level (dB) for one take of known length."""

    needs = ("f0", "loudness")
    gives = ("f0", "loudness")
    scope = "performance"

    def __init__(self, frames, batch=1, every=5, cents=100.0, db=24.0):
        super().__init__()
        points = math.ceil(frames / every) + 1
        self.limits = (cents, db)
        self.pitch = nn.Parameter(torch.zeros(batch, points))
        self.level = nn.Parameter(torch.zeros(batch, points))

    def _curve(self, p, limit, frames):
        x = F.interpolate(p[:, None], size=frames, mode="linear", align_corners=True)[:, 0]
        return limit * torch.tanh(x)

    def forward(self, s: Signal) -> Signal:
        cents = self._curve(self.pitch, self.limits[0], s.frames)
        db = self._curve(self.level, self.limits[1], s.frames)
        return s.with_(f0=s.f0 * 2 ** (cents / 1200), loudness=s.loudness + db)

    def prior(self):
        """Second differences: the least that keeps a curve playable. A learned prior can replace it."""
        return 0.1 * sum(p.diff(n=2, dim=1).square().mean() for p in (self.pitch, self.level))


def note_controls(s: Signal):
    """Per-frame note context every voice may use: age, time left, written pitch, note level."""
    n = s.notes
    t = times(s.frames, n.onset.device)[None, None]
    inside = (t >= n.onset[..., None] - 1e-4) & (t < n.offset[..., None]) & (n.mask[..., None] > 0)
    score = torch.where(inside, n.onset[..., None].expand_as(inside), torch.full_like(t, -1e9))
    best = score.argmax(1)  # the latest note wins an overlap
    sounding = inside.any(1).float()

    def pick(x):
        return x.gather(1, best)

    t = t[:, 0].expand_as(best)
    return {
        "age": (t - pick(n.onset)).clamp_min(0) * sounding,
        "left": (pick(n.offset) - t).clamp_min(0) * sounding,
        "pitch": torch.where(
            sounding > 0, pick(n.pitch), hz_to_midi(s.f0) if s.f0 is not None else pick(n.pitch)
        ),
        "level": pick(n.level),
        "sounding": sounding,
    }
