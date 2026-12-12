"""Evaluate saved predictions after a waveform-to-realization alignment."""

import json
from collections import defaultdict, deque

import mido
import numpy as np

from orchestra.grade import summarize
from scripts.mahler_check import ref_roll, roll, spectrum, warp

from .bounds import CACHE, OUT

LABELS = {
    "FLUTE": 0,
    "OBOE": 1,
    "CLARINET": 2,
    "BASSOON": 3,
    "HORN": 4,
    "TRUMPET": 5,
    "TROMBONE": 6,
    "1ST TIMPANI": 7,
    "2ND TIMPANI": 7,
    "1ST VIOLIN": 8,
    "2ND VIOLIN": 8,
    "VIOLA": 9,
    "CHELLO": 10,
    "CONTRABASS": 11,
}


def reference(i, n):
    mid = mido.MidiFile(f"data/grading/{i}.mid")
    changes = {0: 500000}
    for track in mid.tracks:
        t = 0
        for e in track:
            t += e.time
            if e.type == "set_tempo":
                changes[t] = e.tempo
    ticks, tempo = np.array(sorted(changes.items())).T
    seconds = np.r_[0, np.cumsum(np.diff(ticks) * tempo[:-1] / 1e6 / mid.ticks_per_beat)]

    def sec(t):
        j = np.searchsorted(ticks, t, side="right") - 1
        return seconds[j] + (t - ticks[j]) * tempo[j] / 1e6 / mid.ticks_per_beat

    notes = defaultdict(list)
    for tr in mid.tracks:
        name = tr.name.strip()
        if name not in LABELS:
            continue
        t = 0
        q = defaultdict(deque)
        for e in tr:
            t += e.time
            if e.type not in ("note_on", "note_off"):
                continue
            if e.type == "note_on" and e.velocity:
                q[e.note].append(t)
            elif q[e.note]:
                notes[LABELS[name]].append((sec(q[e.note].popleft()), sec(t), e.note))
    return np.stack([roll(notes[k], n) for k in range(12)])


def grade(i):
    ref = ref_roll(i)
    ix = warp(spectrum(f"data/mahler/{i}.mp3"), ref)
    gold = reference(i, len(ref))[:, ix, :]
    assert np.all(~gold.any(0) | ref[ix])
    out = {}
    data = np.load(CACHE / "mahler" / f"{i}.npz")
    for name in ("original", "control", "room", "other", "self", "tuned", "combined"):
        notes = defaultdict(list)
        for a, b, p, k in data[name]:
            notes[int(k)].append((a, b, int(p)))
        roll_est = np.stack([roll(notes[k], len(ix)) for k in range(12)])
        out[name] = [int((roll_est & gold).sum()), int(roll_est.sum()), int(gold.sum())]
    print(i, {k: round(summarize(v)["f1"], 4) for k, v in out.items()}, flush=True)
    return out


if __name__ == "__main__":
    by_move = {i: grade(i) for i in range(1, 6)}
    total = {k: summarize(np.sum([v[k] for v in by_move.values()], 0)) for k in by_move[1]}
    print("pooled", {k: round(v["f1"], 4) for k, v in total.items()})
    (OUT / "mahler.json").write_text(
        json.dumps({"pooled": total, "per_movement": by_move}, indent=2)
    )
