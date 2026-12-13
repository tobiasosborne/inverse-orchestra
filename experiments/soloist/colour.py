"""Describe vowel-like harmonic colour and level, never the text or a singer's identity."""

from dataclasses import asdict

import numpy as np
from scipy.fft import rfft
from scipy.signal import find_peaks

from experiments.cantabile import Line, Player, Tone
from experiments.cantabile.voice import VOWELS, hz

RATE = 16000
HOP = 200
WINDOW = 1152
FFT = 4096
PARTIALS = 14


def observations(wave, attack):
    """Short harmonic scans over one proposed note, following its local pitch motion."""
    stride = min(HOP, max(48, round((attack.end - attack.start) * RATE / 6)))
    centres = np.arange(
        round(attack.start * RATE), min(round(attack.end * RATE), len(wave)), stride
    )
    if not len(centres):
        raise ValueError("A predicted vocal attack is outside the recording")
    samples = centres[:, None] + np.arange(WINDOW) - WINDOW // 2
    x = np.where((samples >= 0) & (samples < len(wave)), wave[samples.clip(0, len(wave) - 1)], 0.0)
    mag = abs(rfft(x * np.hanning(WINDOW).astype(np.float32), FFT))
    harmonics = np.arange(1, PARTIALS + 1, dtype=float)
    detune = np.arange(-80, 81, 5)
    freq = hz(attack.pitch + detune[:, None] / 100) * harmonics
    ix = np.clip(freq * (FFT / RATE), 0, FFT // 2 - 1)
    left = ix.astype(int)
    q = ix - left
    curve = (mag[:, left] * (1 - q) + mag[:, left + 1] * q) * (freq < 0.45 * RATE)
    norm = np.sqrt((mag**2).sum(axis=1)).clip(min=1e-8)
    vote = np.log1p(85 * curve / norm[:, None, None]).sum(2) - 0.35 * (detune / 60) ** 2
    at = vote.argmax(1)
    body = curve[np.arange(len(at)), at]
    level = 20 * np.log10(1e-7 + np.linalg.norm(body, axis=1))
    return body, level, detune[at], stride


def colour(bank, body, role, key, player):
    """Find a coarse vowel prototype, allowing unknown gain and a bounded spectral tilt."""
    models = [bank.template(role, key, v, player=player)[1] for v in VOWELS]
    k = min(len(models[0]), body.shape[1], int(6200.0 / hz(key)))
    if k < 4:
        return "o", 0.0
    ref = np.log10(np.maximum(np.stack(models)[:, :k], 1.0e-7)) * 10
    signal = np.quantile(body[:, :k], 0.60, axis=0)
    if max(signal) < 1.0e-7:
        return "o", 0.0
    measured = 20 * np.log10(np.maximum(signal / signal.max(), 0.003))
    shape = np.log2(np.arange(1, k + 1))
    residual = measured[None, None] - ref[:, None] - np.arange(-3, 4)[None, :, None] * shape
    residual -= np.median(residual, axis=-1, keepdims=True)
    loss = np.minimum(15.0, abs(residual)).mean(axis=-1).min(axis=1)
    best, second = np.argsort(loss)[:2]
    return VOWELS[best], float(loss[second] - loss[best])


def motion(track, stride):
    if len(track) * stride / RATE < 0.52 or np.ptp(track) < 12:
        return None
    t = np.arange(len(track)) * stride / RATE
    y = track - np.polyval(np.polyfit(t, track, 1), t)
    taper = np.hanning(len(y))
    frequencies = np.arange(3.2, 9.0, 0.1)
    strength = (
        np.abs(np.exp(2j * np.pi * frequencies[:, None] * t) @ (taper * y))
        * 2
        / max(1, taper.sum())
    )
    candidates, _ = find_peaks(strength, height=9.0)
    if not len(candidates):
        return None
    best = candidates[strength[candidates].argmax()]
    if strength[best] < 1.4 * np.median(strength) or not 4.2 <= frequencies[best] <= 7.8:
        return None
    return float(frequencies[best]), float(strength[best])


def fit(bank, events, wave, role):
    """Reduce real waveforms to bounded controls for a library singer."""
    if wave.ndim != 1 or not np.isfinite(wave).all() or not len(events):
        raise ValueError("Expected finite mono audio and a nonempty solo")
    player = Player(tract_shift=-0.2, vibrato_depth=0.78, tilt_db_octave=-0.18)
    profile = []
    motion_data = []
    for a in events:
        y, level, cents, stride = observations(wave, a)
        n = max(1, len(y) // 2)
        start, gap = colour(bank, y[:n], role, a.pitch, player)
        end, margin = colour(bank, y[-n:], role, a.pitch, player)
        if a.end - a.start < 0.60 or start == end or min(margin, gap) < 0.32:
            start, gap = colour(bank, y, role, a.pitch, player)
            end = start
        if gap < 0.06:
            start = end = "o"
        gesture = motion(cents, stride)
        if gesture is not None:
            motion_data.append(gesture)
        profile.append((start, end, float(np.median(level[:n])), float(np.median(level[-n:])), gap))
    centre = float(np.median([0.5 * (s + t) for _, _, s, t, _ in profile]))
    if len(motion_data) >= 5:
        rate, depth = np.median(motion_data, axis=0)
        player = Player(
            tract_shift=-0.2,
            vibrato_depth=float(np.clip(depth / 52, 0.50, 1.08)),
            vibrato_rate=float(np.clip(rate / 5.65, 0.85, 1.16)),
            tilt_db_octave=-0.18,
        )
    tones = []
    for a, (first, last, x, y, margin) in zip(events, profile, strict=True):
        # The concert envelope contains other players. Keep the influence
        # of the projection modest and never turn a weak detection into a shout.
        base = 0.55 * a.velocity + 0.45 * 76
        start = float(np.clip(base + 1.55 * (x - centre), 44, 102))
        stop = float(np.clip(base + 1.55 * (y - centre), 44, 102))
        breath = bool(tones and a.start - tones[-1].end_s > 0.42)
        tones.append(
            Tone(a.start, a.end, a.pitch, first, start, stop, breath=breath, end_vowel=last)
        )
    solo = Line(role, tuple(tones))
    return {
        "role": role,
        "tones": [asdict(t) for t in solo.tones],
        "player": asdict(player),
        "motion_measurements": len(motion_data),
        "caveat": "Coarse vowel controls from the mixture. No text has been inferred.",
    }
