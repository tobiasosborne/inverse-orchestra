"""Offline piano key events and violin annotations. No estimated alignment."""

import csv
from collections import defaultdict, deque

import mido
import numpy as np


def piano(path):
    notes = []
    time = 0.0
    pending = defaultdict(deque)
    for msg in mido.MidiFile(path):
        time += msg.time
        if msg.type not in ("note_on", "note_off"):
            continue
        key = (msg.channel, msg.note)
        if msg.type == "note_on" and msg.velocity:
            pending[key].append(time)
        elif pending[key]:
            start = pending[key].popleft()
            notes.append((start, time, msg.note, 0))
    if any(pending.values()):
        raise ValueError(f"Unclosed piano notes {path}")
    return notes


def violin(path):
    with path.open(encoding="utf-8-sig") as f:
        return [
            (float(row["onset"]), float(row["offset"]), int(float(row["midi"])), 1)
            for row in csv.DictReader(f)
        ]


def reference(folder, identifier):
    events = piano(folder / f"{identifier}_PF.mid") + violin(folder / f"{identifier}_notes_VN.csv")
    if not events or not np.isfinite(events).all():
        raise ValueError("Invalid annotation")
    return np.array(sorted(events))
