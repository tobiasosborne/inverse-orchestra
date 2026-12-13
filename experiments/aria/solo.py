"""One dominant vocal line, with explicit instrumental and silence alternatives."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from experiments.lied.decode import Settings, decode
from experiments.lied.network import KEYS
from experiments.singing import FPS

DEFAULT = Settings(change=6.0, attack=2.0, cut=0.14, off=0.0, release=4.0, minimum=3, width=5)
METHODS = (
    "solo",
    "fixed",
    "nominal",
    "group",
    "register",
    "pitch",
    "steady",
    "motion",
    "no_attack",
)


def score_path(score, onsets, rest, cfg, seconds):
    """Normalize once across all pitches and silence before dynamic programming."""
    null = np.broadcast_to(rest, (1, score.shape[-1]))
    p = np.vstack([null, score])
    p = p / p.sum(axis=0, keepdims=True)
    evidence = np.vstack([p, onsets])
    return decode(evidence, cfg, seconds)


def infer(register, parts, periodic, seconds, *, methods=METHODS):
    """Yield named controls from identical acoustic evidence, without a reference.

    Register predictions have already been restored to the waveform's
    absolute clock and concert pitch. A weak, isolated singer detection
    receives a higher cost than a note within an established phrase.
    """
    n = int(np.ceil(seconds * FPS - 1.0e-9))
    if (
        register.ndim != 4
        or register.shape[1:] != (2, KEYS, n)
        or len(register) < 1
        or parts.shape != (4, KEYS, n)
        or periodic.shape != (KEYS, n)
        or not all(np.isfinite(x).all() and (x >= 0).all() for x in (register, parts, periodic))
    ):
        raise ValueError("Incompatible concert measurements")
    if len(set(methods)) != len(methods) or not set(methods) <= set(METHODS):
        raise ValueError("Unknown or repeated solo method")
    pitch, voice, _, _ = parts
    central = register[0, 0]
    maximum = register[:, 0].max(axis=0)
    mean = register[:, 0].mean(axis=0, dtype=np.float32)
    attack = register[:, 1].mean(axis=0, dtype=np.float32)
    # Agreement of the two readers. Neither is required to produce a
    # thresholded note. Allow small inter-model differences at releases.
    band = np.sqrt(mean * maximum)
    role = voice + 0.12 * maximum_filter1d(voice, 9, axis=1) + 0.025 * pitch
    support = band + 0.08 * gaussian_filter1d(mean, 2, axis=1)
    linked = np.sqrt(support * role)
    baseline = np.sqrt(voice * band)
    anchor = np.clip((baseline.max(axis=0) - 0.12) / 0.28, 0.0, 1.0)
    phrase = gaussian_filter1d(anchor, 1.8 * FPS, mode="nearest")
    # Keep the no-vocal state available across a long take. The density
    # and underlying model posteriors are cues, not calibrated confidence.
    rest = 0.10 + 0.24 * np.exp(-phrase / 0.085)
    for name in methods:
        scores, gates, cost, config = linked, attack, rest, DEFAULT
        if name == "fixed":
            cost = 0.10
        elif name == "nominal":
            scores = np.sqrt(central * role)
            gates = register[0, 1]
            cost = 0.10
        elif name == "group":
            scores, gates, cost = voice, parts[3], 0.29
        elif name == "register":
            scores, cost = maximum, 0.11
        elif name == "pitch":
            scores, cost = np.sqrt(maximum * pitch), 0.17
        elif name == "steady":
            scores = baseline
        elif name == "motion":
            scores = linked * np.exp(np.clip(2 * (periodic - 0.05), -0.4, 0.4))
        elif name == "no_attack":
            config = replace(DEFAULT, attack=0.0)
        contour, notes = score_path(scores, gates, cost, config, seconds)
        yield name, contour, notes
