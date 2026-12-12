"""Post-hoc pitch-frame proxy; alignment is fitted from audio and MIDI only."""

import argparse
import csv
import json
from collections import defaultdict, deque
from pathlib import Path

import mido
import numpy as np

from scripts.mahler_check import FPS, roll, spectrum, warp
from scripts.mahler_reference_grade import digest


def midi_roll(path):
    """Use played MIDI durations and channel/pitch queues; collapse to presence."""
    mid = mido.MidiFile(path)
    changes = {0: 500000}
    for tr in mid.tracks:
        t = 0
        for event in tr:
            t += event.time
            if event.type == "set_tempo":
                if t in changes and t != 0 and changes[t] != event.tempo:
                    raise ValueError("conflicting tempo changes at one tick")
                changes[t] = event.tempo
    ticks = np.array(sorted(changes))
    tempos = np.array([changes[t] for t in ticks])
    seconds = np.r_[0, np.cumsum(np.diff(ticks) * tempos[:-1] / 1e6 / mid.ticks_per_beat)]

    def sec(tick):
        i = np.searchsorted(ticks, tick, side="right") - 1
        return seconds[i] + (tick - ticks[i]) * tempos[i] / 1e6 / mid.ticks_per_beat

    notes = []
    for tr in mid.tracks:
        if "DRUM" in tr.name.upper():
            continue
        active = defaultdict(deque)
        t = 0
        for e in tr:
            t += e.time
            if e.type not in ("note_on", "note_off"):
                continue
            key = (e.channel, e.note)
            if e.type == "note_on" and e.velocity:
                active[key].append(t)
            elif active[key]:
                notes.append((sec(active[key].popleft()), sec(t), e.note))
        if any(active.values()):
            raise ValueError(f"unclosed MIDI notes in {tr.name!r}")
    return roll(notes, round(mid.length * FPS) + 1)


def proxy(audio, midi, notes_csv):
    reference = midi_roll(midi)
    sound = spectrum(audio)
    alignment = warp(sound, reference)
    gold = reference[alignment]
    with open(notes_csv, newline="") as handle:
        notes = [
            (float(row["written_onset_s"]), float(row["written_end_s"]), int(row["midi_pitch"]))
            for row in csv.DictReader(handle)
            if row["staff"] != "Percussion"
        ]
    prediction = roll(notes, len(alignment))

    def measure(target):
        match = int((prediction & target).sum())
        pred = int(prediction.sum())
        ref = int(target.sum())
        return {
            "matched_pitch_frames": match,
            "predicted_pitch_frames": pred,
            "reference_pitch_frames": ref,
            "f1": 2 * match / (pred + ref) if pred + ref else None,
        }

    linear = reference[np.linspace(0, len(reference) - 1, len(prediction)).round().astype(int)]
    return {
        "fps": FPS,
        "seconds": len(prediction) / FPS,
        "audio_midi_warp": measure(gold),
        "linear_time": measure(linear),
        "circular_shift_30_seconds": measure(np.roll(gold, 30 * FPS, axis=0)),
        "alignment": "audio spectrum to MIDI; prediction is not used to fit warp",
        "limitations": "unique pitch presence only, no staff, spelling, written duration or bar accuracy",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("audio", "midi", "notes"):
        p.add_argument("--" + name, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    hashes = {}
    for name in ("audio", "midi", "notes"):
        want = getattr(a, name + "_sha256").lower()
        if digest(getattr(a, name)) != want:
            raise ValueError(f"SHA-256 mismatch: {name}")
        hashes[name] = want
    result = proxy(a.audio, a.midi, a.notes)
    result["sha256"] = hashes
    with Path(a.output).open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
