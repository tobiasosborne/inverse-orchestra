"""What travels down the chain. Every stage takes a Signal and returns a Signal.

Frame i is centred on sample i * HOP, so T frames always go with T * HOP samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import torch
from torch import Tensor

SR = 24000
HOP = 96
FPS = SR // HOP  # 250 control frames per second


def _map(value, fn):
    if isinstance(value, Tensor):
        return fn(value)
    if isinstance(value, Notes):
        return Notes(*(fn(getattr(value, f.name)) for f in fields(value)))
    if isinstance(value, dict):
        return {k: _map(v, fn) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class Notes:
    """Batch of note lists, each tensor shaped (batch, notes). Padding has mask 0."""

    onset: Tensor  # seconds
    offset: Tensor  # seconds
    pitch: Tensor  # MIDI number, fractions allowed
    level: Tensor  # dB, same scale as Signal.loudness
    mask: Tensor  # 1 for a real note, 0 for padding

    def shift(self, seconds):
        return replace(self, onset=self.onset + seconds, offset=self.offset + seconds)


@dataclass(frozen=True)
class Signal:
    """Fields start empty and are filled in by successive stages."""

    notes: Notes | None = None
    f0: Tensor | None = None  # (batch, frames) Hz. Positive everywhere, held through rests.
    loudness: Tensor | None = None  # (batch, frames) RMS level in dB re full scale
    voicing: Tensor | None = None  # (batch, frames) 0 to 1
    player: Tensor | None = None  # (batch,) index into a table of player codes
    code: Tensor | None = None  # (batch, dims) what makes this player this player
    audio: Tensor | None = None  # (batch, channels, samples)
    extra: dict = field(default_factory=dict)  # anything else, keyed by name

    def with_(self, **changes):
        return replace(self, **changes)

    def to(self, device):
        return Signal(
            **{f.name: _map(getattr(self, f.name), lambda x: x.to(device)) for f in fields(self)}
        )

    def detach(self):
        return Signal(
            **{f.name: _map(getattr(self, f.name), lambda x: x.detach()) for f in fields(self)}
        )

    @property
    def frames(self):
        for x in (self.f0, self.loudness, self.voicing):
            if x is not None:
                return x.shape[1]
        if self.audio is not None:
            return self.audio.shape[-1] // HOP
        if "frames" in self.extra:
            return int(self.extra["frames"])
        raise ValueError("No length. Give controls, audio or extra['frames'].")

    @property
    def device(self):
        for f in fields(self):
            x = getattr(self, f.name)
            x = x.onset if isinstance(x, Notes) else x
            if isinstance(x, Tensor):
                return x.device
        return torch.device("cpu")

    def has(self, name):
        return getattr(self, name, None) is not None or name in self.extra


def times(frames, device=None):
    return torch.arange(frames, device=device, dtype=torch.float32) / FPS


def midi_to_hz(pitch):
    return 440.0 * 2.0 ** ((pitch - 69) / 12)


def hz_to_midi(hz):
    return 69 + 12 * torch.log2(hz.clamp_min(1e-3) / 440.0)
