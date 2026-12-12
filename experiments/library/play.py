"""Shared instrumental response, independent player gestures and a dry oscillator bank."""

import hashlib
import itertools
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt

from .features import (
    CONTROL_NAMES,
    LIMIT,
    N_BANDS,
    NOISE_EDGES,
    STRINGS,
    VELOCITIES,
    VERSION,
    H,
    hz,
    norm,
)


@dataclass(frozen=True)
class Note:
    """One sounding pitch, performance onset and hold. Times are in seconds."""

    chair: str
    pitch: float
    start_s: float
    duration_s: float
    velocity: int = 80
    articulation: str = "normal"
    end_velocity: int | None = None

    def __post_init__(self):
        if not (isinstance(self.chair, str) and self.chair and 0 <= self.pitch <= 127):
            raise ValueError("Invalid chair or concert MIDI pitch")
        velocities = (
            [self.velocity] if self.end_velocity is None else [self.velocity, self.end_velocity]
        )
        if not all(isinstance(v, int) and 1 <= v <= 127 for v in velocities):
            raise ValueError("Invalid velocity")
        if not (
            np.isfinite([self.start_s, self.duration_s]).all()
            and self.start_s >= 0
            and self.duration_s > 0
        ):
            raise ValueError("Invalid onset or hold")
        if self.articulation not in ("normal", "legato", "short", "accent", "pizzicato"):
            raise ValueError("Unsupported articulation")


@dataclass(frozen=True)
class Player:
    """Per-chair controls. None takes the measured vibrato value."""

    family: str
    tilt_db_per_octave: float = 0.0
    detune_cents: float = 0.0
    vibrato_hz: float | None = None
    vibrato_cents: float | None = None
    attack_scale: float = 1.0
    release_scale: float = 1.0
    noise_scale: float = 1.0
    motion_scale: float = 1.0
    harmonic_db: tuple[float, ...] = ()
    seed: int = 0

    def __post_init__(self):
        object.__setattr__(self, "harmonic_db", tuple(self.harmonic_db))
        if not (
            self.family
            and abs(self.tilt_db_per_octave) <= 8
            and abs(self.detune_cents) <= 100
            and (self.vibrato_hz is None or 0 <= self.vibrato_hz <= 12)
            and (self.vibrato_cents is None or 0 <= self.vibrato_cents <= 100)
            and 0.25 <= self.attack_scale <= 4
            and 0.25 <= self.release_scale <= 4
            and 0 <= self.noise_scale <= 3
            and 0 <= self.motion_scale <= 2
            and len(self.harmonic_db) <= len(H)
            and all(abs(v) <= 15 for v in self.harmonic_db)
            and isinstance(self.seed, int)
        ):
            raise ValueError("Unsupported player controls")


@dataclass(frozen=True)
class Envelope:
    """Dry 100 Hz controls, including end points. No audio samples or phases.

    amplitudes[t, h-1] is the peak sine amplitude at h * f0_hz[t].
    noise_rms[t, b] is band RMS. All levels are linear.
    """

    time_s: np.ndarray
    f0_hz: np.ndarray
    amplitudes: np.ndarray
    noise_rms: np.ndarray


@lru_cache(maxsize=16)
def filters(sr):
    return [
        butter(2, (lo, min(hi, sr * 0.48)), btype="bandpass", fs=sr, output="sos")
        if lo < sr * 0.48
        else None
        for lo, hi in itertools.pairwise(NOISE_EDGES)
    ]


def random_stream(note, player, purpose):
    # The chair and note onset determine the gesture independently of iteration order.
    tag = json.dumps([note.chair, float(note.start_s), player.seed, purpose])
    seed = int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "big")
    return np.random.default_rng(seed)


def interpolate(grid, pitch, velocity):
    p = int(np.clip(pitch, 0, 126))
    v = np.clip((velocity - 44) / 18, 0, 4)
    j = min(3, int(v))
    row = grid[p] * (1 - (pitch - p)) + grid[p + 1] * (pitch - p)
    return row[j] * (1 - (v - j)) + row[j + 1] * (v - j)


class Library:
    """Compiled Iowa bank. All audio and fitting dependencies end at the NPZ."""

    def __init__(self, path="runs/library/bank.npz", *, sample_rate=24000, a4_hz=440.0):
        if not (
            isinstance(sample_rate, int) and 8000 <= sample_rate <= 192000 and 400 <= a4_hz <= 480
        ):
            raise ValueError("Invalid sample rate or concert tuning")
        self.sample_rate = sample_rate
        self.a4_hz = a4_hz
        with Path(path).open("rb") as f:
            self.digest = hashlib.file_digest(f, "sha256").hexdigest()
        with np.load(path, allow_pickle=False) as archive:
            self._meta = json.loads(str(archive["metadata"]))
            if self._meta["version"] != VERSION:
                raise ValueError("Unrecognized library format")
            names = self._meta["voices"]
            self._index = {v: i for i, v in enumerate(names)}
            if len(self._index) != len(names) or not names:
                raise ValueError("Invalid voice list")
            self.instruments = tuple(v for v in names if "/" not in v)
            size = len(names)

            def table(key, *dims):
                data = archive[key]
                if data.shape != (size, 128, 5, *dims) or not np.isfinite(data).all():
                    raise ValueError(f"Malformed {key} grid")
                data.flags.writeable = False
                return data

            self._shape = table("shape", 2, len(H))
            self._noise = table("noise", 2, N_BANDS)
            self._controls = table("controls", len(CONTROL_NAMES))
            if np.any(self._shape < 0) or np.any(self._noise < 0):
                raise ValueError("Expected nonnegative amplitudes")

    def metadata(self):
        return {
            **json.loads(json.dumps(self._meta)),
            "sha256": self.digest,
            "sample_rate": self.sample_rate,
            "a4_hz": self.a4_hz,
        }

    def _voice(self, family, pluck):
        name = family + ("/pizzicato" if pluck else "")
        if name not in self._index:
            raise ValueError(f"No model for {name}")
        return self._index[name]

    def support(self, instrument, pitch, *, pizzicato=False):
        """Nearest recorded pitch distance in semitones, keyed by dynamic anchor."""
        if not 0 <= pitch <= 127:
            raise ValueError("Invalid pitch")
        key = self._meta["voices"][self._voice(instrument, pizzicato)]
        anchors = self._meta["sources"][key]["pitches"]
        return {
            int(v): min(abs(pitch - p) for p in pitches)
            for v, pitches in zip(VELOCITIES, anchors, strict=True)
        }

    def _partials(self, f0):
        h = H[(H * f0 < 0.46 * self.sample_rate) & (H * f0 < LIMIT)]
        if len(h) == 0:
            raise ValueError("Fundamental lies outside the rendering band")
        return h

    def _shape_at(self, index, pitch, velocity, player, h):
        shape = interpolate(self._shape[index], pitch, velocity)[:, : len(h)]
        correction = player.tilt_db_per_octave * np.log2(h)
        n = min(len(h), len(player.harmonic_db))
        correction[:n] += player.harmonic_db[:n]
        if not shape.any():
            raise ValueError("No spectral support at requested pitch")
        return norm(shape * np.power(10, correction / 20))

    def template(
        self, instrument, pitch, velocity=80, phase="sustain", *, player=None, pizzicato=False
    ):
        """Return nominal Hz and unit-sum partial energies, without pitch tracking or noise."""
        if not (0 <= pitch <= 127 and 1 <= velocity <= 127 and phase in ("attack", "sustain")):
            raise ValueError("Invalid pitch, velocity or phase")
        player = player or Player(instrument)
        if player.family != instrument:
            raise ValueError("Player and instrument disagree")
        index = self._voice(instrument, pizzicato)
        f0 = hz(pitch + player.detune_cents / 100, self.a4_hz)
        h = self._partials(f0)
        shape = self._shape_at(index, pitch, velocity, player, h)
        return f0 * h, shape[int(phase == "sustain")] ** 2

    def trajectory(self, note, player, *, previous=None):
        """Return the controls used for rendering. Times are relative to the attack."""
        pluck = note.articulation == "pizzicato"
        index = self._voice(player.family, pluck)
        rng = random_stream(note, player, "motion")
        linked = note.articulation == "legato"
        hold = note.duration_s * (0.53 if note.articulation == "short" else 1)
        p, v = note.pitch, note.velocity
        rise, tail, sweep, rate, depth, flutter, level, decay = interpolate(
            self._controls[index], p, v
        )
        rise = min(hold * 0.5, rise * player.attack_scale * (0.37 if linked else 1))
        tail = max(0.018, tail * player.release_scale)
        t = np.linspace(0, hold + tail, max(5, round((hold + tail) * 100) + 1))
        progress = np.minimum(1, t / hold)
        target_v = note.end_velocity or v
        shape_t = progress[:, None]
        if pluck:
            rate = depth = 0
        else:
            rate = rate if player.vibrato_hz is None else player.vibrato_hz
            depth = depth if player.vibrato_cents is None else player.vibrato_cents
        if linked and previous is not None and previous.chair == note.chair:
            gap = note.start_s - previous.start_s - previous.duration_s
            if abs(gap) <= 0.06:
                sweep += np.clip((previous.pitch - p) * 12, -55, 55)
        # Work at control rate. Correlated motion keeps the partial stack together.
        z = gaussian_filter1d(rng.standard_normal((len(t), 4)), 2.8, axis=0) * 3
        phase = np.cumsum(rate * (1 + 0.035 * z[:, 0])) * (t[1] * 2 * np.pi)
        vibrato = np.sin(phase + rng.uniform(-np.pi, np.pi)) * depth
        vibrato *= np.clip((t - 0.04) / 0.15, 0, 1) * (1 + 0.11 * z[:, 1])
        drift = z[:, 2] * (2.1 if player.family in STRINGS else 1.15)
        bend = sweep * np.exp(-t / 0.034) + vibrato + drift
        cents = player.detune_cents + player.motion_scale * bend.clip(-100, 100)
        freq = hz(p + cents / 100, self.a4_hz)
        h = self._partials(np.max(freq))
        first = self._shape_at(index, p, v, player, h)
        final = first if target_v == v else self._shape_at(index, p, target_v, player, h)
        blend = np.exp(-t[:, None] / max(0.01, rise * 1.3))
        shape = first[0] * blend + (1 - blend) * (first[1] + shape_t * (final[1] - first[1]))
        rough = gaussian_filter1d(rng.normal(size=shape.shape), 1.8, axis=0)
        shape *= np.exp(player.motion_scale * (0.18 * rough + 0.025 * z[:, 1:2] * np.log2(h)))
        if pluck:
            shape *= np.exp(-2.2 * t[:, None] * np.log2(h))
        shape = norm(shape)

        air = interpolate(self._noise[index], p, v)
        noise = (air[0] * blend + air[1] * (1 - blend)) * player.noise_scale
        noise[:, NOISE_EDGES[:-1] >= self.sample_rate * 0.48] = 0
        level_end = interpolate(self._controls[index], p, target_v)[6]
        gain_db = level + progress * (level_end - level)
        gain_db += 0.15 * (
            (v + progress * (target_v - v)) - np.clip(v + progress * (target_v - v), 44, 116)
        )
        gain_db += player.motion_scale * flutter * z[:, 3]
        gain_db -= decay * t
        gain = 0.055 * np.power(10, gain_db / 20)
        gain *= np.sin(np.minimum(1, t / max(rise, 0.001)) * np.pi / 2) ** 2
        gain *= np.cos(np.clip((t - hold) / tail, 0, 1) * np.pi / 2) ** 2
        if note.articulation == "accent":
            gain *= 1 + 0.62 * np.exp(-t / 0.10)
        gain[-1] = 0
        return Envelope(t, freq, shape * gain[:, None] * np.sqrt(2), noise * gain[:, None])

    def tone(self, note, player, *, previous=None):
        """Render one mono float32 tone, including its release, at time zero."""
        env = self.trajectory(note, player, previous=previous)
        rng = random_stream(note, player, "carrier")
        sr = self.sample_rate
        t = np.arange(round(env.time_s[-1] * sr)) / sr
        phase = np.cumsum(np.interp(t, env.time_s, env.f0_hz)) * 2 * np.pi / sr
        y = np.zeros_like(phase)
        for k, amplitude in enumerate(env.amplitudes.T, 1):
            offset = rng.uniform(-np.pi, np.pi)
            if np.max(amplitude) > 1e-7:
                y += np.sin(phase * k + offset) * np.interp(t, env.time_s, amplitude)
        if player.noise_scale:
            for filt, amp in zip(filters(sr), env.noise_rms.T, strict=True):
                if filt is not None:
                    band = sosfilt(filt, rng.standard_normal(len(y)))
                    y += band / max(1e-9, np.std(band)) * np.interp(t, env.time_s, amp)
        return y.astype(np.float32)

    def render(self, notes, players, seconds):
        """A fixed-length dry mono stem per chair, including silent players."""
        if not (np.isfinite(seconds) and seconds * self.sample_rate >= 1):
            raise ValueError("Expected a positive rendering duration")
        count = round(seconds * self.sample_rate)
        stems = {chair: np.zeros(count, dtype=np.float32) for chair in players}
        previous = {}
        for note in sorted(notes, key=lambda n: (n.start_s, n.chair, n.pitch)):
            if note.chair not in players:
                raise ValueError(f"Missing player for {note.chair}")
            start = round(note.start_s * self.sample_rate)
            if round((note.start_s + note.duration_s) * self.sample_rate) > count:
                raise ValueError("Rendering would truncate a note")
            y = self.tone(note, players[note.chair], previous=previous.get(note.chair))
            n = min(count - start, len(y))
            stems[note.chair][start : start + n] += y[:n]
            previous[note.chair] = note
        return stems
