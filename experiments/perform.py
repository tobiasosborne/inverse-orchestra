"""Perform new score events from a frozen wind bank, with no source audio access."""

import itertools
from dataclasses import dataclass

import mido
import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from .oboe import frequency
from .wind import BANDS, PARTS, RATE, H, interpolate, timepoints

PAN = (-0.46, -0.20, 0.20, 0.48, -0.35, 0.35, -0.10, 0.10)
TRIM = (-3.2, -2.0, -0.8, -1.8, -1.2, -2.4, 0.4, -0.9)
FILTERS = [
    butter(2, pair, btype="bandpass", fs=RATE, output="sos") for pair in itertools.pairwise(BANDS)
]


@dataclass(frozen=True)
class Event:
    part: int
    beat: float
    length: float
    pitch: int
    velocity: int


def read_midi(path):
    """Fixed-tempo concert-pitch MIDI, one monophonic staff per named track."""
    score = mido.MidiFile(path)
    events = []
    tempo = None
    seen = set()
    for track in score.tracks:
        t = 0
        active = None
        for msg in track:
            t += msg.time
            if msg.type == "set_tempo":
                if tempo is not None and tempo != msg.tempo:
                    raise ValueError("Supply a single notated tempo")
                tempo = msg.tempo
            if msg.type not in ("note_on", "note_off"):
                continue
            if track.name not in PARTS:
                raise ValueError(f"Unknown track {track.name}")
            i = PARTS.index(track.name)
            if msg.type == "note_on" and msg.velocity:
                if active is not None:
                    raise ValueError(f"Overlapping notes on {track.name}")
                active = (t, msg.note, msg.velocity)
            else:
                if active is None or active[1] != msg.note or t <= active[0]:
                    raise ValueError("Invalid note-off")
                start, p, v = active
                events.append(
                    Event(i, start / score.ticks_per_beat, (t - start) / score.ticks_per_beat, p, v)
                )
                active = None
        if active is not None or (track.name in PARTS and track.name in seen):
            raise ValueError("Unclosed note or repeated staff")
        seen.add(track.name)
    if not events:
        raise ValueError("Empty performance")
    return events, (tempo or 500000) / 1e6


def clock(events, beat_seconds, conduct):
    end = max(e.beat + e.length for e in events)
    beats = np.linspace(0, end, int(np.ceil(end * 16)) + 1)
    if conduct:
        # A shared phrase plan, independent of the calibration chorale.
        position = beats / end
        scale = np.interp(position, *np.array(conduct).T[:2])
    else:
        scale = np.ones_like(beats)
    time = (
        0.35 + np.r_[0, np.cumsum(np.diff(beats) * beat_seconds * 0.5 * (scale[1:] + scale[:-1]))]
    )
    return lambda b: float(np.interp(b, beats, time)), end


def plan(events, seconds, timing, conduct, seed):
    """The common clock moves every desk. Breath load affects individual entrances."""
    when, end = clock(events, seconds, conduct)
    result = []
    for j in range(len(PARTS)):
        rng = np.random.default_rng(seed + j)
        bias, jitter = timing[j]
        line = sorted((e for e in events if e.part == j), key=lambda e: e.beat)
        previous = 0.0
        load = 0.0
        takes = []
        for e in line:
            cue = when(e.beat)
            hold = when(e.beat + e.length) - cue
            load *= np.exp(-max(0, cue - previous) / 0.27)
            # Modest deviations only. Different recording setups also contribute
            # to the observed cross-player delay.
            deviation = np.clip(
                0.38 * bias + rng.normal(0, min(0.014, jitter * 0.45)) + 0.008 * load, -0.04, 0.04
            )
            deviation = np.clip(deviation, -hold * 0.2, hold * 0.2)
            start = cue + deviation
            weight = (
                np.interp((e.beat + 0.5 * e.length) / end, *np.array(conduct).T[[0, 2]])
                if conduct
                else 0
            )
            velocity = float(np.clip(e.velocity + weight - 2.5 * load, 20, 115))
            takes.append(
                {
                    "part": j,
                    "pitch": e.pitch,
                    "beat": e.beat,
                    "cue": cue,
                    "start": float(start),
                    "hold": hold,
                    "velocity": velocity,
                    "load": float(load),
                }
            )
            load = min(1.0, load + hold * (velocity / 74) ** 1.4 / 7)
            previous = cue + hold
        for i, n in enumerate(takes):
            gap = takes[i + 1]["start"] - n["start"] if i + 1 < len(takes) else np.inf
            length = min(n["hold"], gap)
            if length < 0.08:
                raise ValueError("This wind model needs at least 80 ms between attacks")
            rest = 0.018 + max(n["load"] - 0.72, 0) * 0.15
            if i + 1 < len(takes) and n["pitch"] == takes[i + 1]["pitch"]:
                rest += 0.035
            n["duration"] = float(max(0.075, length - min(rest, length * 0.2)))
        result.extend(takes)
    return result, when(end) + 2.5


def tone(voice, event, rng):
    """Render variable partial levels, correlated pitch drift and newly generated air."""
    pitch = event["pitch"]
    duration = event["duration"]
    shape, cents = interpolate(voice, pitch)
    points = timepoints(duration)
    t = np.arange(round(points[-1] * RATE)) / RATE
    slow = np.linspace(0, t[-1], max(3, int(t[-1] * 14)))
    drift = np.interp(t, slow, rng.normal(size=len(slow)))
    rate, depth = voice["vibrato"]
    scatter, volume = voice["scatter"]
    deviation = 7 + 0.67 * (cents - 7) + rng.normal(0, min(0.3 * scatter, 4))
    bend = np.interp(t, points, np.clip(voice["bend"], -25, 25))
    vibrato = (
        min(depth, 13)
        * np.sin(2 * np.pi * rate * t + rng.uniform(-np.pi, np.pi))
        * np.clip((t - 0.05) / 0.2, 0, 1)
    )
    total = deviation + 0.65 * bend + vibrato + drift * (1.4 + event["load"])
    phi = np.cumsum(frequency(pitch + total / 100)) * (2 * np.pi / RATE)
    # Force continuous zero boundaries even when the calibration note was slurred.
    env = np.sin(0.5 * np.pi * np.clip(t / min(0.032, duration * 0.20), 0, 1)) ** 2
    env *= np.clip((t[-1] - t) / (points[-1] - duration + 0.008), 0, 1) ** 1.5
    velocity = event["velocity"]
    gain = (
        10 ** ((TRIM[event["part"]] + rng.normal(0, min(1, volume * 0.22))) / 20)
        * (velocity / 76) ** 1.55
    )
    swell = 1 + 0.09 * np.sin(np.pi * t / t[-1]) + 0.015 * drift
    slope = np.clip((velocity - 65) / 115, -0.25, 0.25)
    levels = shape[:, : len(H)] * H**slope
    levels *= rng.lognormal(0, 0.045, len(H))
    levels[:, frequency(pitch) * H > 0.46 * RATE] = 0
    levels /= max(1e-6, np.linalg.norm(levels[10]))
    # Sample-time interpolation keeps the envelope of each partial smooth.
    y = np.zeros_like(t)
    for k, a in zip(H, levels.T, strict=True):
        if a.max() < 0.0006:
            continue
        shimmer = 1 + 0.045 * np.interp(t, slow, rng.normal(size=len(slow)))
        y += np.sin(k * phi + rng.uniform(-np.pi, np.pi)) * np.interp(t, points, a) * shimmer
    for filt, profile in zip(FILTERS, shape[:, len(H) :].T, strict=True):
        noise = sosfilt(filt, rng.standard_normal(len(t)))
        y += np.interp(t, points, profile) * noise / max(np.std(noise), 1e-8)
    return env * swell * y * gain


def room(stems, seconds, seed):
    """Stereo placement and early paths per chair, then shared diffuse late energy."""
    rng = np.random.default_rng(seed)
    mix = np.zeros((len(stems[0]), 2))
    t = np.arange(round(seconds * RATE)) / RATE
    common = stems.sum(axis=0)
    for side in range(2):
        sign = side * 2 - 1
        for x, pan in zip(stems, PAN, strict=True):
            mix[:, side] += x * np.sqrt(0.5 * (1 + sign * pan))
            for ms, amount in [(13, 0.18), (24, 0.14), (35, 0.11), (48, 0.08)]:
                delay = round((ms + rng.uniform(-4, 4) + sign * pan * 2) * RATE / 1000)
                mix[delay:, side] += amount * x[:-delay]
        tail = lfilter([0.34], [1, -0.66], rng.standard_normal(len(t)))
        tail *= (t > 0.039) * 10 ** (-3 * (t - 0.039) / seconds)
        tail *= 0.23 / np.linalg.norm(tail)
        mix[:, side] += fftconvolve(common, tail)[: len(common)]
    return mix


def dry_stems(bank, events, seconds, conduct=None, seed=617):
    """Freeze the performance before adding optional sounds or applying room response."""
    schedule, horizon = plan(events, seconds, bank["timing"], conduct, seed)
    stems = np.zeros((len(PARTS), round(RATE * horizon)), dtype=np.float32)
    ledger = []
    for i, name in enumerate(PARTS):
        rng = np.random.default_rng(seed + 100 + i)
        voice = {k.split("_", 1)[1]: bank[k] for k in bank if k.startswith(name + "_")}
        for e in schedule:
            if e["part"] != i:
                continue
            a = round(e["start"] * RATE)
            x = tone(voice, e, rng)
            stems[i, a : a + len(x)] += x
            ledger.append(
                {
                    **e,
                    "observed_pitch": bool(e["pitch"] in voice["pitches"]),
                    "outside": bool(not voice["pitches"][0] <= e["pitch"] <= voice["pitches"][-1]),
                }
            )
    return stems, ledger


def perform(bank, events, seconds, conduct=None, seed=617, hall=1.55):
    stems, ledger = dry_stems(bank, events, seconds, conduct, seed)
    wet = room(stems, hall, seed + 200)
    audio = wet * (0.91 / max(abs(wet).max(), 1e-10))
    return audio, ledger
