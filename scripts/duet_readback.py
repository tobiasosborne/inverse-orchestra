"""Re-perform a transcribed duet with its tempo changes, using only score MIDI and player models."""

import argparse
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
import torch

from experiments.duet.concert import NAMES, SEED, room
from experiments.duet.players import RATE, bowed, piano_key
from experiments.phrase.performance import render

from .bow_play import BANK, renderer, rms
from .duet_data import dump, sha
from .phrase_fit import FILE
from .transition_fit import BANK as TRANSITIONS
from .transition_fit import load

LEAD = 0.35


def schedule(path):
    """Integrate the conductor track exactly. Preserve chords and separate piano hands."""
    midi = mido.MidiFile(path)
    if midi.type == 2 or midi.ticks_per_beat <= 0:
        raise ValueError("Expected synchronous metrical MIDI")
    tempo = {0: 500000}
    rows = []
    for track in midi.tracks:
        tick = 0
        pending = {}
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                if msg.tempo <= 0:
                    raise ValueError("Invalid tempo")
                tempo[tick] = msg.tempo
            elif msg.type in ("note_on", "note_off"):
                if track.name not in NAMES:
                    raise ValueError(f"Expected named staves {NAMES}")
                key = msg.channel, msg.note
                if msg.type == "note_on" and msg.velocity:
                    if key in pending:
                        raise ValueError("Duplicate key in one staff")
                    pending[key] = tick, msg.velocity
                else:
                    if key not in pending:
                        raise ValueError("Unmatched note release")
                    start, v = pending.pop(key)
                    if tick <= start:
                        raise ValueError("Nonpositive duration")
                    rows.append((NAMES.index(track.name), start, tick, msg.note, v))
        if pending:
            raise ValueError("Unclosed notes")
    if not rows:
        raise ValueError("No pitched events")
    ticks = sorted(tempo)
    seconds = np.r_[
        0,
        np.cumsum(np.diff(ticks) * np.array([tempo[v] for v in ticks[:-1]], float))
        / (midi.ticks_per_beat * 1e6),
    ]

    def at(t):
        j = np.searchsorted(ticks, t, side="right") - 1
        return float(
            seconds[j] + mido.tick2second(t - ticks[j], midi.ticks_per_beat, tempo[ticks[j]])
        )

    return [(k, at(a), at(b), p, v) for k, a, b, p, v in sorted(rows)]


def compile_parts(rows):
    line = []
    keyboard = []
    # Carry piano resonance briefly beyond the written duration, but damp
    # before striking the same key again. Time zero is the first written bar.
    next_key = {}
    for k, a, b, p, v in sorted(rows, key=lambda r: r[1], reverse=True):
        if k:
            release = min(b + 0.23, next_key.get(p, b + 1) - 0.012)
            keyboard.append((k, a + LEAD, max(0.04, release - a), p, v))
            next_key[p] = a
        else:
            line.append((a + LEAD, b + LEAD, p, v))
    return sorted(line), sorted(keyboard)


def perform(path, dest, *, bank=BANK, player="context"):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Use a new folder for the performance")
    if player not in ("context", "phrase"):
        raise ValueError("Unknown violin")
    torch.set_num_threads(1)
    rows = schedule(path)
    violin, keyboard = compile_parts(rows)
    with np.load(bank) as f:
        voices = [
            {k.split("_", 1)[1]: f[k] for k in f if k.startswith(s + "_")}
            for s in ("violin", "piano")
        ]
    count = round(RATE * (max(b for _, _, b, _, _ in rows) + LEAD + 2.7))
    stems = np.zeros((3, count))
    rng = np.random.default_rng(SEED + 50)
    for k, start, hold, p, v in keyboard:
        sound = piano_key(voices[1], p, hold, v, rng)
        a = round(start * RATE)
        stems[k, a : a + len(sound)] += sound * (0.8 if k == 1 else 0.82)
    joins = []
    if violin:
        controls = []
        for j, (start, stop, p, v) in enumerate(violin):
            length = stop - start
            hold = max(0.055, length - min(0.035, length * 0.1))
            controls.append({"part": 0, "start": start, "hold": hold, "pitch": p, "velocity": v})
            # Set the average violin level with the original calibrated bank.
            last = violin[j - 1] if j else None
            linked = bool(last and abs(start - last[1]) < 0.001 and abs(p - last[2]) <= 7)
            first = bowed(voices[0], p, hold, v, last[2] if last else p, linked, rng)
            a = round(start * RATE)
            stems[0, a : a + len(first)] += first
        score = np.asarray(violin)[:, :3]
        with np.load(FILE) as f:
            model = dict(f)
        joins, takes = render(renderer(), score, controls, count, load(), model, draws=1)
        voice = takes[player][0].astype(float)
        stems[0] = voice * rms(stems[0]) / max(1e-8, rms(voice))
    sound = room(stems, 1.52, SEED + 7)
    if not np.isfinite(sound).all() or abs(sound).max() < 1e-8:
        raise ValueError("Invalid rendition")
    sound *= 0.89 / abs(sound).max()
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "readback.wav"
    sf.write(file, sound, RATE, subtype="PCM_24")
    report = {
        "midi": sha(path),
        "bank": sha(bank),
        "joins": len(joins),
        "events": len(rows),
        "violin": len(violin),
        "piano": len(keyboard),
        "player": player,
        "lead": LEAD,
        "transitions": sha(TRANSITIONS) if violin else None,
        "variation": sha(FILE) if violin else None,
        "wav": sha(file),
        "duration": len(sound) / RATE,
    }
    dump(dest / "readback.json", report)
    print(file, report["events"], "notes", len(joins), "joins", report["wav"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--player", choices=("context", "phrase"), default="context")
    parser.add_argument("--bank", type=Path, default=BANK)
    args = parser.parse_args()
    perform(args.midi, args.out, player=args.player, bank=args.bank)
