"""Render a new score using only a fitted bank, fresh oscillators and new room paths."""

from collections import defaultdict

import mido
import numpy as np
from scipy.signal import fftconvolve, lfilter

from .players import RATE, bowed, piano_key

SEED = 1321
NAMES = ("Violin", "Piano RH", "Piano LH")


def events(path):
    file = mido.MidiFile(path)
    if {t.name for t in file.tracks if any(x.type == "note_on" for x in t)} != set(NAMES):
        raise ValueError(f"Expected {NAMES}")
    rows = []
    tempo = 500000
    for track in file.tracks:
        pending = {}
        t = 0
        for msg in track:
            t += msg.time
            if msg.type == "set_tempo":
                if t:
                    raise ValueError("Supply the nominal tempo only")
                tempo = msg.tempo
            if msg.type == "note_on" and msg.velocity:
                if msg.note in pending:
                    raise ValueError("A key is already active")
                pending[msg.note] = (t, msg.velocity)
            elif msg.type in ("note_on", "note_off"):
                a, v = pending.pop(msg.note)
                if a >= t:
                    raise ValueError("Invalid length")
                rows.append(
                    (
                        NAMES.index(track.name),
                        a / file.ticks_per_beat,
                        t / file.ticks_per_beat,
                        msg.note,
                        v,
                    )
                )
        if pending:
            raise ValueError("Open notes")
    return sorted(rows), tempo / 1e6


def timing(rows, step, profile, plan, rng):
    # AR(1) fluctuations resampled from timing statistics. No source beat times
    # or note sequence survive in the bank.
    end = max(r[2] for r in rows)
    b = np.linspace(0, end, int(np.ceil(end * 12)) + 1)
    lag, jitter, spread, memory = profile
    memory = np.clip(memory, -0.3, 0.85)
    noise = lfilter([np.sqrt(1 - memory**2)], [1, -memory], rng.standard_normal(int(end) + 3))
    pulses = 1 + np.clip(spread, 0.01, 0.095) * np.interp(b, np.arange(len(noise)), noise)
    if plan:
        position, stretch, _ = np.array(plan).T
        pulses *= np.interp(b / end, position, stretch)
    seconds = 0.41 + np.r_[0, np.cumsum(np.diff(b) * pulses[1:] * step)]
    when = {t: float(np.interp(t, b, seconds)) for _, a, z, _, _ in rows for t in (a, z)}
    bow_offset = np.clip(lag, -0.035, 0.035)
    bow_scatter = min(0.019, jitter * 0.72)
    attacks = {}
    for part, a, _, _, _ in rows:
        key = (part, a)
        if key not in attacks:
            attacks[key] = when[a] + (
                rng.normal(bow_offset, bow_scatter)
                if part == 0
                else rng.normal(0.004 if part == 1 else -0.003, 0.005)
            )
    return when, attacks, end


def room(stems, rt, seed):
    """Section-specific early returns with a correlated stereo late tail."""
    rng = np.random.default_rng(seed)
    n = stems.shape[1]
    direct = np.zeros((n, 2))
    t = np.arange(round(RATE * rt)) / RATE
    shared = rng.standard_normal(len(t))
    for k, x in enumerate(stems):
        pan = (-0.29, 0.34, 0.09)[k]
        for side in range(2):
            s = 2 * side - 1
            direct[:, side] += x * np.sqrt(0.5 * (1 + s * pan))
            for ms, amount in ((12, 0.13), (24, 0.11), (36, 0.09), (47, 0.065)):
                delay = round((ms + rng.uniform(-2, 2) + s * pan * 2.7) * RATE / 1000)
                direct[delay:, side] += amount * x[:-delay]
    for side in range(2):
        response = lfilter([0.3], [1, -0.70], 0.44 * shared + rng.standard_normal(len(t)))
        response *= (t > 0.039) * 10 ** (-3 * (t - 0.039) / rt)
        response *= 0.23 / np.linalg.norm(response)
        direct[:, side] += fftconvolve(stems.sum(axis=0), response)[:n]
    return direct


def dry(bank, rows, step, plan=None, seed=SEED):
    rng = np.random.default_rng(seed)
    when, attacks, end = timing(rows, step, bank["timing"], plan, rng)
    stems = np.zeros((3, round((when[end] + 2.7) * RATE)), np.float32)
    voices = [
        {k.split("_", 1)[1]: bank[k] for k in bank if k.startswith(name + "_")}
        for name in ("violin", "piano")
    ]
    hand = defaultdict(list)
    for part, a, b, p, v in rows:
        hand[part].append((a, b, p, v))
    trace = []
    for part, line in hand.items():
        voice = voices[min(part, 1)]
        for j, (a, b, p, v) in enumerate(line):
            at = attacks[part, a]
            stop = when[b]
            vel = v + rng.normal(0, 2.1)
            if plan:
                position, _, swell = np.array(plan).T
                vel += np.interp((a + b) / 2 / end, position, swell)
            vel = float(np.clip(vel, 30, 105))
            if part == 0:
                linked = j > 0 and line[j - 1][1] == a and abs(line[j - 1][2] - p) <= 7
                next_at = attacks[part, line[j + 1][0]] if j + 1 < len(line) else stop + 0.2
                lead = min(0.035, max(0, next_at - at) * 0.1)
                hold = max(0.055, min(stop, next_at) - at - lead)
                y = bowed(voice, p, hold, vel, line[j - 1][2] if j else p, linked, rng)
            else:
                at += rng.uniform(-0.005, 0.005) + 0.00085 * (p - (66 if part == 1 else 48))
                # Short pedaling to the next half-bar, lifted at a return to the same key.
                sustain = min(0.78, 0.28 + max(0, (np.ceil((a + 0.01) / 1.5) * 1.5 - b) * step))
                same = next(
                    (attacks[part, t] for t, _, k, _ in line[j + 1 :] if k == p),
                    stop + sustain + 0.1,
                )
                hold = max(0.05, min(same - 0.016, stop + sustain) - at)
                y = piano_key(voice, p, hold, vel, rng) * (0.80 if part == 1 else 0.82)
            start = round(at * RATE)
            stems[part, start : start + len(y)] += y
            trace.append(
                {
                    "part": part,
                    "beat": a,
                    "pitch": p,
                    "start": float(at),
                    "hold": float(hold),
                    "velocity": vel,
                    "observed": bool(p in voice["anchors"]),
                }
            )
    return stems, trace


def perform(bank, rows, step, plan=None, seed=SEED):
    stems, trace = dry(bank, rows, step, plan, seed)
    x = room(stems, 1.52, seed + 7)
    return x * (0.89 / max(1e-8, abs(x).max())), trace
