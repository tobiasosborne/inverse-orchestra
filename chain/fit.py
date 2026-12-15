"""Fit chosen scopes of a chain to a recording by gradient descent."""

from __future__ import annotations

import math
import os
from dataclasses import replace

import torch

from . import losses
from .signal import HOP, SR, Signal


def device(fraction=None):
    """CUDA if present, capped so that several agents can share one card (CHAIN_GPU_FRACTION)."""
    if not torch.cuda.is_available():
        return torch.device("cpu")
    share = float(fraction or os.environ.get("CHAIN_GPU_FRACTION", "0.24"))
    torch.cuda.set_per_process_memory_fraction(min(1.0, share))
    return torch.device("cuda")


def crop(s: Signal, start, frames):
    """A window of control frames, with note times moved to match."""

    def cut(x):
        return None if x is None else x[:, start : start + frames]

    return replace(
        s,
        notes=None if s.notes is None else s.notes.shift(-start * HOP / SR),
        f0=cut(s.f0),
        loudness=cut(s.loudness),
        voicing=cut(s.voicing),
        audio=None if s.audio is None else s.audio[..., start * HOP : (start + frames) * HOP],
        extra={**s.extra, "frames": frames},
    )


def stack(signals):
    """Join single-item signals of equal length into a batch, padding the note lists."""

    def cat(name):
        xs = [getattr(s, name) for s in signals]
        return None if xs[0] is None else torch.cat(xs)

    notes = None
    if signals[0].notes is not None:
        k = max(s.notes.onset.shape[1] for s in signals)

        def pad(x):
            return torch.nn.functional.pad(x, (0, k - x.shape[1]))

        first = type(signals[0].notes)
        notes = first(
            *(
                torch.cat([pad(getattr(s.notes, f)) for s in signals])
                for f in ("onset", "offset", "pitch", "level", "mask")
            )
        )
    names = ("f0", "loudness", "voicing", "player", "code", "audio")
    return Signal(notes=notes, extra=signals[0].extra, **{n: cat(n) for n in names})


def fit(
    chain,
    signal: Signal,
    target,
    scopes=("player", "recording"),
    steps=600,
    lr=1e-2,
    seconds=2.0,
    preroll=0.5,
    batch=4,
    loss=losses.default,
    penalty=None,
    seed=0,
    log=None,
):
    """Adapt `chain` in place so that chain(signal) sounds like target (1, channels, samples).

    For an Ensemble give a dict of signals, one per part. Random windows are used unless an
    ensemble or the performance scope is fitted, because performance curves have a fixed length. `preroll` lets the room ring before the loss starts counting. Each stage's own
    prior() is always added to the loss. `penalty(chain)` can add more.
    """
    parameters = chain.only(*scopes)
    parts = list(signal.values()) if isinstance(signal, dict) else [signal]
    total_frames = parts[0].frames
    if not parameters:
        raise ValueError(f"No parameters in {scopes}")
    optimizer = torch.optim.Adam(parameters, lr=lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: 0.5 * (1 + math.cos(math.pi * min(1, i / steps))) * 0.95 + 0.05
    )
    rng = torch.Generator().manual_seed(seed)
    whole = "performance" in scopes or isinstance(signal, dict)
    skip = 0 if whole else round(preroll * 250)
    window = total_frames if whole else min(total_frames, round(seconds * 250) + skip)
    history = []
    for step in range(steps):
        if whole:
            x, y = signal, target
        else:
            at = torch.randint(0, total_frames - window + 1, (batch,), generator=rng).tolist()
            x = stack([crop(signal, a, window) for a in at])
            y = torch.cat([target[..., a * HOP : (a + window) * HOP] for a in at])
        out = chain(x).audio
        value = loss(out[..., skip * HOP :], y[..., skip * HOP :])
        total = value + chain.prior() + (0 if penalty is None else penalty(chain))
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        schedule.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            history.append((step, float(value.detach())))
            if log:
                log(*history[-1])
    chain.requires_grad_(True)
    return history
