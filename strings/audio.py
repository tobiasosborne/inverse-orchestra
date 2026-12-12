"""Harmonic evidence on the original performance clock. No score input."""

from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import stft

SR = 16000
HOP = 240
WINDOW = 2048
FFT = 4096
PARTIALS = 16


def fundamental(pitch):
    return 440 * np.exp2((np.asarray(pitch) - 69) / 12)


@dataclass
class Tone:
    row: int
    a: float
    b: float
    p: int
    strength: float
    attack: float
    x: int = 0
    y: int = 0
    description: object = None
    changes: list = field(default_factory=list)


class Spectra:
    def __init__(self, path, tuning):
        signal, rate = sf.read(path, dtype="float32")
        if signal.ndim > 1:
            signal = signal.mean(axis=1)
        self.samples = soxr.resample(signal, rate, SR)
        self.tuning = float(tuning)
        self.f, self.t, self.z = stft(
            self.samples, SR, nperseg=WINDOW, noverlap=WINDOW - HOP, nfft=FFT
        )
        self.mag = abs(self.z)
        self.lanes = {}

    def lane(self, p):
        if p not in self.lanes:
            # Search for a common instantaneous tuning across harmonics.
            cents = np.arange(-65, 66, 5) + self.tuning
            base = fundamental(p + cents / 100)
            h = np.arange(1, PARTIALS + 1)
            bins = (base[:, None] * h) * (FFT / SR)
            track = np.zeros((len(cents), len(self.t)))
            for j in range(7):
                pos = bins[:, j]
                if pos.max() >= len(self.f) - 1:
                    break
                k = pos.astype(int)
                vals = self.mag[k] + (pos - k)[:, None] * (self.mag[k + 1] - self.mag[k])
                track += np.sqrt(vals) / (1 + j) ** 0.55
            best = track.argmax(0)
            peaks = np.rint(bins[best]).astype(int)
            band = np.minimum(peaks, len(self.f) - 2)
            bounds = np.arange(len(self.t))[:, None]
            amp = np.maximum.reduce([self.mag[band + off, bounds] for off in (-1, 0, 1)])
            amp[peaks >= len(self.f) - 1] = 0
            self.lanes[p] = base[best], cents[best], amp
        return self.lanes[p]

    def continuous(self, p, t):
        """Relative depth of the trough in the first harmonics at a proposed join."""
        _, _, amp = self.lane(p)
        energy = np.linalg.norm(amp[:, :5], axis=1)
        delta = self.t - t
        left = energy[(delta < -0.07) & (delta > -0.22)]
        right = energy[(delta > 0.07) & (delta < 0.22)]
        join = energy[abs(delta) < 0.075]
        if min(len(left), len(right), len(join)) == 0:
            return 0.0
        return float(
            np.quantile(join, 0.20) / max(1e-8, np.sqrt(np.median(left) * np.median(right)))
        )

    def features(self, n, notes):
        """Use only exposed partials in the attack, central body and release."""
        _, cents, amp = self.lane(n.p)
        indices = np.flatnonzero((self.t >= n.a) & (self.t < n.b))
        if not len(indices):
            indices = [np.argmin(abs(self.t - n.a))]
        times = self.t[indices]
        bins = fundamental(n.p + cents[indices, None] / 100) * np.arange(1, PARTIALS + 1)
        clear = bins < SR * 0.46
        for other in notes:
            if other == n or other.b <= n.a or other.a >= n.b:
                continue
            active = (other.a < times) & (times < other.b)
            f = fundamental(other.p + self.tuning / 100)
            clear[active] &= abs(
                bins[active] - np.maximum(1, np.rint(bins[active] / f)) * f
            ) > np.maximum(14, bins[active] * 0.018)
        profile = amp[indices]
        body = (times - n.a > min(0.095, 0.22 * (n.b - n.a))) & (n.b - times > 0.045)
        if body.sum() < 3:
            body[:] = True
        mask = clear & body[:, None]
        exposed = mask.sum(0) >= body.sum() * 0.35
        levels = (profile * mask).sum(axis=0) / np.maximum(mask.sum(0), 1)
        partials = np.sqrt(levels)
        partials /= np.linalg.norm(partials) + 1e-7
        f0 = cents[indices][body]
        centered = f0 - np.mean(f0)
        vibrato = 0.0
        if len(f0) > 24 and centered.std() > 3:
            freq = np.fft.rfftfreq(256, HOP / SR)
            spectrum = abs(np.fft.rfft(centered * np.hanning(len(centered)), 256))
            sel = (freq >= 3.5) & (freq <= 9)
            vibrato = float(freq[sel][np.argmax(spectrum[sel])])
        env = np.linalg.norm(profile[:, :5], axis=1)
        sustain = np.median(env[body]) + 1e-8
        rise = np.mean(env[: max(1, min(6, len(env) // 3))]) / sustain
        return {
            "overtones": partials,
            "mask": exposed,
            "cents": float(np.median(f0)),
            "spread": float(np.std(f0)),
            "vibrato": vibrato,
            "attack_ratio": float(rise),
            "level": float(sustain),
        }
