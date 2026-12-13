"""One solo melody heard in two recordings, with separate timing and attack decisions."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from experiments.aria.solo import DEFAULT, score_path
from experiments.singing import FPS


@dataclass(frozen=True)
class Evidence:
    score: np.ndarray
    attack: np.ndarray
    rest: np.ndarray
    support: np.ndarray
    duration: float

    def decode(self):
        return score_path(self.score, self.attack, self.rest, DEFAULT, self.duration)


def evidence(register, parts, seconds):
    """Retain the complete field of the frozen single-performance reader."""
    pitch, voice, _, _ = parts
    maximum = register[:, 0].max(axis=0)
    mean = register[:, 0].mean(axis=0, dtype=np.float32)
    attack = register[:, 1].mean(axis=0, dtype=np.float32)
    band = np.sqrt(mean * maximum)
    role = voice + 0.12 * maximum_filter1d(voice, 9, axis=1) + 0.025 * pitch
    support = band + 0.08 * gaussian_filter1d(mean, 2, axis=1)
    linked = np.sqrt(support * role)
    baseline = np.sqrt(voice * band)
    anchor = np.clip((baseline.max(axis=0) - 0.12) / 0.28, 0.0, 1.0)
    phrase = gaussian_filter1d(anchor, 1.8 * FPS, mode="nearest")
    rest = 0.10 + 0.24 * np.exp(-phrase / 0.085)
    active = np.maximum(maximum_filter1d(pitch, 5, axis=1), np.sqrt(np.maximum(mean, 0)))
    return Evidence(linked, attack, rest, active, seconds)


def project(x, positions, shift):
    if not np.isfinite(positions).all() or positions.ndim != 1:
        raise ValueError("A finite sampling time is needed for each frame")
    grid = np.clip(positions * FPS, 0, x.shape[1] - 1)
    lo = grid.astype(int)
    hi = np.minimum(lo + 1, x.shape[1] - 1)
    u = grid - lo
    y = x[:, lo] * (1 - u) + x[:, hi] * u
    if shift:
        y = np.roll(y, shift, axis=0)
        if shift > 0:
            y[:shift] = 0
        else:
            y[shift:] = 0
    return y


def merge(local, peer, match, *, gate=True, support=True, sham=0, mode="pool", strength=1.0):
    """No reliability means identity. Pool strengths on a shared linear scale."""
    if (
        not 0 <= strength <= 1
        or not np.isfinite(sham)
        or mode not in ("pool", "other", "agreement")
    ):
        raise ValueError("Invalid combination")
    if strength == 0 or not match.accepted:
        return local
    seconds, trust = match.coordinates(np.arange(len(local.rest)) / FPS)
    shift = match.transpose_right
    if sham:
        seconds = (seconds + sham) % peer.duration
    if not gate:
        trust = np.ones(len(seconds))
    if not np.any(trust):
        return local
    old = local.score / local.rest
    other = project(peer.score / peer.rest, seconds, shift)
    new_attack = project(peer.attack, seconds, shift)
    if mode == "other":
        return Evidence(other, new_attack, np.ones_like(local.rest), local.support, local.duration)
    # The proposal of a new pitch requires local support. Lack of peer
    # evidence may still reduce an inconsistent claim on a confident frame.
    if support:
        other = np.where(
            other > old, old + (other - old) * np.sqrt(local.support.clip(0, 1)), other
        )
    proposed = 0.5 * (old + other) if mode == "pool" else np.sqrt(old * other)
    q = trust[None, :] * strength
    return Evidence(
        (old + q * (proposed - old)) * local.rest,
        local.attack + (0.5 * q) * (new_attack - local.attack),
        local.rest,
        local.support,
        local.duration,
    )


def variants(a, b, match):
    yield "single", a
    yield "paired", merge(a, b, match)
    yield "no_support", merge(a, b, match, support=False)
    yield "no_gate", merge(a, b, match, gate=False)
    yield "agreement", merge(a, b, match, mode="agreement")
    yield "other", merge(a, b, match, mode="other", gate=False)
    yield "displaced", merge(a, b, match, sham=13.0)
    yield "weak", merge(a, b, match, strength=0.5)
