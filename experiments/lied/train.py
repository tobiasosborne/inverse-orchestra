"""Sample randomly retimed contiguous passages. Apply the same warp to note targets."""

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from experiments.singing import FPS, FRAMES, HOP, PITCH_MIN, SAMPLES

from .control import prepare
from .measure import Reference
from .network import KEYS


def targets(ref, length):
    voice, _ = ref.frames(length)
    data = np.zeros((length, 1 + 2 * 128), np.float32)
    data[:, 0] = voice
    times = np.arange(length) / FPS
    for (a, b), p in zip(
        np.searchsorted(times, ref.piano[:, :2]), ref.piano[:, 2].astype(int), strict=True
    ):
        data[a:b, 1 + p] = 1
    for onset, _, pitch in ref.voice:
        lo = max(0, round(onset * FPS) - 3)
        hi = min(length, round(onset * FPS) + 4)
        pulse = np.exp(-0.5 * ((times[lo:hi] - onset) * FPS / 1.1) ** 2)
        col = 129 + int(pitch)
        data[lo:hi, col] = np.maximum(data[lo:hi, col], pulse)
    return data


class Passages:
    def __init__(self, folder, rows, device):
        signals, truth, lengths = [], [], []
        self.events = []
        for row in rows:
            x, n = prepare(*sf.read(folder / "wav" / (row["wave"] + ".wav"), dtype="float32"))
            ref = Reference.load(folder / "csv" / (row["notes"] + ".csv"))
            signals.append(np.pad(x, (0, n * HOP - len(x))))
            truth.append(targets(ref, n))
            self.events.append(ref.voice[:, [0, 2]])
            lengths.append(n)
        self.wave = torch.from_numpy(np.concatenate(signals)).to(device)
        self.data = torch.from_numpy(np.vstack(truth)).to(device)
        self.device = device
        self.lengths = np.array(lengths)
        self.base = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.steps = int(sum(lengths) / FRAMES)
        self.samples = torch.arange(SAMPLES, device=device)[None]
        self.keys = torch.arange(KEYS, device=device)[None, None] + PITCH_MIN

    def batch(self, size, rng, augment):
        device = self.device
        shift = rng.integers(-4, 7, size) if augment else np.zeros(size, int)
        speed = np.exp2((shift + rng.uniform(-0.17, 0.17, size)) / 12) if augment else np.ones(size)
        songs = rng.choice(len(self.lengths), size=size, p=self.lengths / sum(self.lengths))
        start = self.base[songs] + np.floor(
            rng.random(size) * (self.lengths[songs] - FRAMES * speed - 2)
        ).astype(int)
        events = []
        for i, k in enumerate(songs):
            local = self.events[k]
            on = (local[:, 0] * FPS - (start[i] - self.base[k])) / speed[i]
            event = local[(on >= 0) & (on < FRAMES), 1].astype(int) + shift[i] - PITCH_MIN + 1
            events.append(event)
        sequence = torch.from_numpy(np.concatenate(events)).long()
        lengths = torch.tensor([len(row) for row in events], dtype=torch.long)
        start = torch.tensor(start, device=device)
        shift = torch.tensor(shift, device=device)
        rate = torch.tensor(speed, dtype=torch.float32, device=device)
        positions = self.samples * rate[:, None]
        idx = positions.long()
        absolute = idx + start[:, None] * HOP
        x = torch.lerp(self.wave[absolute], self.wave[absolute + 1], positions - idx)
        if augment:
            # Unknown spectral balance and a low noise floor.
            tilt = torch.tensor(rng.uniform(-0.35, 0.8, (size, 1)), device=device, dtype=x.dtype)
            x[:, 1:] = x[:, 1:] - tilt * x[:, :-1]
            noise = torch.tensor(rng.uniform(0, 0.044, (size, 1)), device=device, dtype=x.dtype)
            x = x + x.square().mean(1, keepdim=True).sqrt() * noise * torch.randn_like(x)
        steps = torch.arange(FRAMES, device=device)[None] * rate[:, None]
        y = self.data[(start[:, None] + steps.round().long())]
        p = y[:, :, 0].long()
        pitch = torch.where(p > 0, p + shift[:, None] - PITCH_MIN + 1, 0)
        if torch.any((pitch < 0) | (pitch > KEYS)):
            raise ValueError("Voice out of range")
        shifted = (self.keys - shift[:, None, None]).expand(-1, FRAMES, -1)
        keys = torch.gather(y, 2, 1 + shifted)
        attacks = torch.gather(y, 2, 129 + shifted)
        return x, pitch, attacks.transpose(1, 2), keys.transpose(1, 2), sequence, lengths


def loss(outputs, target, attack_weight=1.0, keyboard_weight=0.5, ctc=0.06):
    voice, attacks, piano = outputs
    pitch, pulses, keys, seq, lengths = target
    error = F.cross_entropy(voice.float(), pitch, reduction="none")
    # Keep errors from inaccurate alignments from dominating the easy notes.
    h = error.clamp(max=3.0) + 0.25 * (error - 3.0).relu()
    primary = h.mean()
    log_event = attacks.float().log_softmax(1)
    target = pulses / 2.75
    blank = (1 - target.sum(1, keepdim=True)).clamp(0, 1)
    weights = torch.cat((blank, target), 1)
    onset = -(log_event * weights).sum(1).mean()
    total = primary + attack_weight * onset
    if ctc > 0:
        n = torch.full_like(lengths, FRAMES)
        # Evaluate CTC on the host to avoid nondeterministic atomic updates.
        order = F.ctc_loss(
            log_event.permute(2, 0, 1).cpu(), seq, n, lengths, reduction="sum", zero_infinity=True
        )
        total = total + ctc * (order / lengths.sum().clamp(min=len(lengths))).to(total.device)
    key = F.binary_cross_entropy_with_logits(piano.float(), keys, reduction="none")
    return total + keyboard_weight * (key * (1 + 6 * keys)).mean()
