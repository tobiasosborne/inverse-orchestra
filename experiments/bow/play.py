"""Generate new bow strokes from a learned spectral response and performance controls."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt

from .analysis import BANDS, RATE, H, hz, norm
from .network import predict

FILTERS = [
    butter(2, pair, btype="bandpass", fs=RATE, output="sos") for pair in itertools.pairwise(BANDS)
]


@dataclass
class Performer:
    net: object
    motions: dict
    phases: np.ndarray

    def choose(self, pitch, hold, level, rng):
        source = self.motions["meta"]
        # Duration is important for preserving the speed of natural vibrato.
        error = (
            ((source[:, 0] - pitch) / 3.2) ** 2
            + (np.log(source[:, 1] / hold) / 0.24) ** 2
            + ((source[:, 2] - level) / 5.0) ** 2
        )
        candidates = np.argsort(error)[:6]
        weights = np.exp(-0.6 * (error[candidates] - error[candidates[0]]))
        return int(rng.choice(candidates, p=weights / weights.sum()))

    def controls(self, note, previous, rng):
        pitch = note["pitch"]
        hold = note["hold"]
        level = (note["velocity"] - 70) * 0.19
        j = self.choose(pitch, hold, level, rng)
        lo, hi = self.motions["index"][j : j + 2]
        stroke = self.motions["curves"][lo:hi].astype(float)
        # Recenter the intonation of the borrowed gesture while keeping its contour.
        bend = stroke[:, 0]
        core = bend[len(bend) // 5 : len(bend) - len(bend) // 5]
        center = float(np.median(core))
        bend = bend - center + np.clip(center, 4, 23)
        volume = stroke[:, 1] * 0.25
        age = np.linspace(0, hold, max(9, round(hold * 100) + 1))
        old = np.linspace(0, hold, len(bend))
        cents = np.interp(age, old, bend)
        db = np.interp(age, old, volume)
        link = False
        if previous is not None:
            gap = note["start"] - previous["start"] - previous["hold"]
            jump = previous["pitch"] - pitch
            link = gap < 0.065 and abs(jump) <= 7
            if link:
                cents += np.clip(13 * jump, -58, 58) * np.exp(-age / 0.029)
        level_curve = level + np.clip(0.77 * db, -19, 4)
        control = np.column_stack(
            [np.full(len(age), pitch), age, hold - age, cents.clip(-88, 95), level_curve]
        )
        return control, j, link

    def bow(self, note, previous, rng, *, capture=None):
        control, gesture, linked = self.controls(note, previous, rng)
        tones, air = predict(self.net, control)
        n = len(control)
        # Low-rate residual changes are correlated across the harmonics.
        z = gaussian_filter1d(rng.normal(size=tones.shape), 1.6, axis=0)
        z = z @ self.motions["residual"].T
        tones *= 10 ** (z.clip(-4, 4) / 20)
        tones = gaussian_filter1d(tones, 0.52, axis=0)
        tones /= norm(tones)
        time = control[:, 1]
        hold = time[-1]
        t = np.arange(round(RATE * (hold + 0.085))) / RATE
        freq = hz(np.interp(t, time, control[:, 0] + control[:, 3] / 100))
        phi = np.cumsum(freq) * 2 * np.pi / RATE + rng.uniform(-np.pi, np.pi)
        y = np.zeros_like(t)
        if capture is not None:
            # A continuation of the ungated oscillators on both sides lets a
            # second renderer choose the instant of handoff. No new RNG draws.
            size = round(0.25 * RATE)
            lead = np.arange(-size, 0)
            tail = np.arange(1, size + 1)
            phases = np.stack(
                (
                    phi[0] + lead * freq[0] * (2 * np.pi / RATE),
                    phi[-1] + tail * freq[-1] * (2 * np.pi / RATE),
                )
            )
            support = np.zeros_like(phases)
        for k, mag in zip(H, tones.T, strict=True):
            if k * freq.max() > 0.48 * RATE or mag.max() < 0.0006:
                continue
            drift = np.interp(t, time, np.cumsum(rng.normal(0, 0.026 + 0.002 * k, n)))
            y += np.sin(k * phi + self.phases[k - 1] + drift) * np.interp(t, time, mag)
            if capture is not None:
                support += mag[[0, -1], None] * np.sin(
                    k * phases + self.phases[k - 1] + drift[[0, -1], None]
                )
        noise = np.zeros_like(t)
        for filt, volume in zip(FILTERS, air.T, strict=True):
            ripple = sosfilt(filt, rng.standard_normal(len(t)))
            noise += ripple / max(1e-10, np.std(ripple)) * np.interp(t, time, volume.clip(0, 0.08))
        if capture is not None:
            taper = np.clip(np.minimum(t, t[-1] - t) / 0.004, 0, 1)
            capture.append((np.r_[support[0], y + noise * (0.81 * taper), support[1]], size))
        y += noise * 0.81
        db = control[:, 4]
        envelope = 10 ** (np.interp(t, time, db) / 20)
        attack = min(0.014 if linked else 0.031, hold * 0.27)
        envelope *= np.sin(np.clip(t / attack, 0, 1) * np.pi / 2) ** 2
        envelope *= np.cos(np.clip((t - hold) / 0.085, 0, 1) * np.pi / 2) ** 2
        return y * envelope, gesture

    def play(self, trace, count, seed=300):
        rng = np.random.default_rng(seed)
        y = np.zeros(count)
        used = []
        previous = None
        for note in trace:
            if note["part"] != 0:
                continue
            start = round(note["start"] * RATE)
            signal, gesture = self.bow(note, previous, rng)
            y[start : start + len(signal)] += signal
            used.append(gesture)
            previous = note
        return y, used
