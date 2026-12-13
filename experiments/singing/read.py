"""Portable voice estimates from anonymous windows and unlabelled concert audio."""

import numpy as np
import torch
from scipy.ndimage import median_filter

from . import FPS, FRAMES, HOP, SAMPLES
from .measure import decision
from .network import features, load, probabilities

METHODS = ("comb", "single", "ensemble", "smooth")


def comb(x):
    """Fixed harmonic salience control. The decision threshold is set on development audio."""
    weight = 1 / torch.arange(1, 9, device=x.device).float().sqrt()[None, :, None, None]
    z = (weight * (x[:, :8] + 0.65 * x[:, 10:18])).sum(dim=1) / weight.sum()
    confidence = (z.amax(1) - z.mean(1)).clamp(0, 8)
    return confidence, torch.softmax(4 * z, dim=1)


class Reader:
    def __init__(self, models, device="cpu"):
        self.device = device
        self.models = tuple(load(path, digest, device)[0] for path, digest in models)
        if not self.models:
            raise ValueError("Supply at least one singing model")

    @torch.no_grad()
    def read(self, waves):
        waves = np.asarray(waves, dtype=np.float32)
        if waves.ndim != 2 or waves.shape[1] != SAMPLES or not np.isfinite(waves).all():
            raise ValueError("Expected finite mono eight-second windows")
        x = features(torch.from_numpy(waves).to(self.device))
        logits = [model(x).float() for model in self.models]
        mean = torch.stack([e.softmax(1) for e in logits]).mean(0)
        methods = {
            "comb": comb(x),
            "single": probabilities(logits[0]),
            "ensemble": (1 - mean[:, 0], mean[:, 1:]),
        }
        result = {}
        for name, (presence, energy) in methods.items():
            voice = presence.cpu().numpy()
            pitch = decision(voice, energy.cpu().numpy(), 0.0)
            result[name] = np.stack((voice, pitch), axis=1).astype(np.float32)
        result["smooth"] = median_filter(result["ensemble"], size=(1, 1, 3), mode="nearest")
        return result

    def track(self, audio, *, batch=12):
        """Use two seconds of context on each internal side. Never repeat an output frame."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Expected nonempty mono audio")
        count = (len(audio) + HOP - 1) // HOP
        starts = np.arange(0, max(0, count - FRAMES) + 1, FRAMES // 2)
        if starts[-1] + FRAMES < count:
            starts = np.r_[starts, count - FRAMES]
        padded = np.pad(audio, (0, max(0, int(starts[-1]) * HOP + SAMPLES - len(audio))))
        cuts = np.r_[0, (starts[:-1] + starts[1:] + FRAMES) // 2, count]
        values = {k: np.empty((2, count), np.float32) for k in METHODS}
        for a in range(0, len(starts), batch):
            offsets = starts[a : a + batch]
            raw = self.read(np.stack([padded[t * HOP : t * HOP + SAMPLES] for t in offsets]))
            for i, t in enumerate(offsets):
                left, right = cuts[a + i : a + i + 2]
                for k, v in values.items():
                    v[:, left:right] = raw[k][i, :, left - t : right - t]
        return values


def voiced(track, cut):
    return np.where(track[..., 0, :] >= cut, track[..., 1, :], 0.0)


def runs(track, cut):
    """Continuous voice regions for review. These are not inferred syllables or note values."""
    pitch = voiced(track, cut)
    active = pitch > 0
    changes = np.diff(np.r_[False, active, False].astype(int))
    regions = []
    for a, b in zip(np.flatnonzero(changes > 0), np.flatnonzero(changes < 0), strict=True):
        regions.append(
            {
                "start": a / FPS,
                "end": b / FPS,
                "median_pitch": float(np.median(pitch[a:b])),
                "mean_presence": float(track[0, a:b].mean()),
            }
        )
    return regions
