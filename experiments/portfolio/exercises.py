"""Make paired orchestral training mixtures with identical decisions on the page."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from experiments.library.play import Note, Player
from orchestra.parts import PARTS

RATE = 16000
SECTIONS = (*range(7), 8, 9, 10, 11, 17)
MUSICAL_TIME = 36
FRAMES = (MUSICAL_TIME + 2) * RATE
FAMILIES = (tuple(range(4)), (4, 5, 6, 17), (8, 9, 10, 11))


@dataclass(frozen=True)
class Event:
    seat: int
    part: int
    onset: float
    end: float
    pitch: int
    velocity: int
    cents: float


def exercise(index):
    """Related and mixed families, varied registers, several players and real unisons."""
    random = np.random.default_rng(85531 + index)
    n = int(random.integers(2, 7))
    main = SECTIONS[index % len(SECTIONS)]
    bag = next(g for g in FAMILIES if main in g) if index % 3 else SECTIONS
    choices = random.choice(bag, n - 1, replace=n > len(bag))
    roster = (main, *map(int, choices))
    speed = float(random.uniform(0.22, 0.52))
    key = int(random.integers(12))
    gain = int(random.integers(55, 105))
    detune = random.uniform(-14.0, 14.0)
    notes = []
    for seat, part in enumerate(roster):
        spec = PARTS[part]
        low, high = spec.low, min(99, spec.high)
        anchor = random.uniform(low + 0.20 * (high - low), low + 0.75 * (high - low))
        phrase = int(random.choice([-1, 1]))
        start = 0
        pitch = anchor
        inclination = random.normal(0.0, 8.0)
        while start * speed < MUSICAL_TIME - 1.6:
            size = int(random.choice((1, 2, 3, 4), p=(0.56, 0.29, 0.05, 0.10)))
            if random.random() > 0.14:
                root = key + (0, 5, 7, 0, 9, 2, 7, 0)[(start // 4) % 8]
                if random.random() < 0.30:
                    phrase = -phrase
                pool = np.arange(low, high + 1)
                degree = (pool - root) % 12
                harmony = np.where(np.isin(degree, [0, 4, 7]), 2.8, 1.0)
                center = 0.70 * pitch + 0.30 * anchor + phrase
                move = harmony * np.exp(-0.5 * ((pool - center) / 4.3) ** 2)
                pitch = int(random.choice(pool, p=move / move.sum()))
                onset = 0.35 + start * speed + random.normal(0.0, 0.019)
                span = min(1.48, size * speed * random.uniform(0.58, 1.04))
                cents = detune + inclination + random.normal(0, 5.0)
                velocity = int(np.clip(gain + random.normal(0, 22), 30, 120))
                notes.append(Event(seat, part, onset, onset + span, pitch, velocity, cents))
            start += size
    return tuple(sorted(notes, key=lambda e: (e.onset, e.seat)))


def stage(x, rng):
    """Fixed player EQ, early room reflections and band-limited decay."""
    y = sosfilt(butter(2, rng.uniform(2000, 7200), fs=RATE, output="sos"), x)
    x = x + (y - x) * rng.uniform(-0.5, 0.75)
    rt = rng.uniform(0.22, 1.8)
    time = np.arange(round(RATE * rt)) / RATE
    air = sosfilt(
        butter(1, rng.uniform(900, 6200), fs=RATE, output="sos"), rng.normal(size=len(time))
    )
    h = air * np.exp(-6.908 * time / rt)
    h[: round(0.014 * RATE)] = 0
    h *= rng.uniform(0.02, 0.38) / max(1.0e-6, np.linalg.norm(h))
    h[0] = 1.0
    for _ in range(5):
        h[int(rng.integers(80, 1250))] += rng.uniform(-0.15, 0.15)
    return fftconvolve(x, h)[: len(x)] * rng.uniform(0.5, 1.25)


def perform(index, events, bank, fragments=None):
    rng = np.random.default_rng(1357 + index)
    mix = np.zeros(FRAMES, float)
    for seat in sorted({e.seat for e in events}):
        stem = np.zeros_like(mix)
        tilt = rng.uniform(-1.6, 1.6)
        for k, event in enumerate(events):
            if event.seat != seat:
                continue
            t = round(event.onset * RATE)
            length = event.end - event.onset
            if fragments is None:
                player = Player(
                    PARTS[event.part].name,
                    detune_cents=event.cents,
                    tilt_db_per_octave=tilt,
                    seed=index * 100 + seat,
                )
                note = Note(str(seat), event.pitch, event.onset, length, event.velocity)
                y = bank.tone(note, player)
            else:
                y = fragments(event, index * 10000 + k)
            # Equalize the loudness of a reference velocity. Each event then
            # receives its own performed loudness and a separate chair gain.
            y = y[: len(stem) - t]
            rms = np.sqrt(np.mean(y[: round(RATE * length)] ** 2))
            stem[t : t + len(y)] += y * (event.velocity / 80) ** 1.5 / max(1.0e-6, rms)
        mix += stage(stem, rng)
    mix /= np.sqrt(np.mean(mix**2)) + 0.00001
    noise = sosfilt(
        butter(1, rng.uniform(450, 6500), fs=RATE, output="sos"), rng.normal(size=len(mix))
    )
    mix += 10.0 ** (rng.uniform(-48, -24) / 20) * noise
    peak = max(abs(mix).max(), 1.0e-6)
    return np.tanh(mix * rng.uniform(0.45, 1.8) / peak).astype(np.float32)
