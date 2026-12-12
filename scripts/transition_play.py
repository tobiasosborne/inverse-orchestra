"""Re-render Night Ferry with only the violin joins varied."""

import json

import numpy as np
import soundfile as sf
import torch

from experiments.bow.analysis import RATE
from experiments.bow.transitions import measure, render
from experiments.duet.concert import SEED, dry, events, room

from .bow_play import BANK, MIDI, OUT, renderer, rms
from .duet_data import dump, sha
from .transition_fit import BANK as TRANSITIONS
from .transition_fit import RESULT, load
from .wind_play import DIRECTION

DEST = RESULT / "night-ferry"
BASE = "1125c6e1511205fc8ef34235486ca2bd0cd9848ad2bf1c47827e5e852020eb61"


def nominal(rows, line):
    """Distinguish a written break from the scheduler's small early key releases."""
    melody = [r for r in rows if r[0] == 0]
    score = []
    for i, ((_, start, stop, p, _), note) in enumerate(zip(melody, line, strict=True)):
        if start != note["beat"] or p != note["pitch"]:
            raise ValueError("Performance and score disagree")
        end = note["start"] + note["hold"]
        if i + 1 < len(line) and melody[i + 1][1] == stop:
            end = line[i + 1]["start"]
        score.append([note["start"], end, p])
    return np.array(score)


def play():
    torch.set_num_threads(2)
    performer = renderer()
    with np.load(BANK) as bank:
        players = dict(bank)
    notes, step = events(MIDI)
    plan = [(bar / 24, ratio, offset) for bar, ratio, offset in DIRECTION]
    stems, trace = dry(players, notes, step, plan)
    line = [n for n in trace if n["part"] == 0]
    score = nominal(notes, line)
    sounds, report, used = render(performer, score, line, stems.shape[1], load())
    source = room(stems, 1.52, SEED + 7)
    piano = stems.copy()
    piano[0] = 0
    accompaniment = room(piano, 1.52, SEED + 7)
    gain = rms(stems[0]) / rms(sounds["original"])
    DEST.mkdir(parents=True, exist_ok=True)
    stats = {}
    starts = score[[row[0] for row in report], 0]

    def save(key, x):
        if not np.isfinite(x).all() or abs(x).max() >= 1:
            raise ValueError("Invalid signal or insufficient headroom")
        f = DEST / (key + ".wav")
        sf.write(f, x, RATE, subtype="PCM_24")
        return sha(f)

    for k, value in sounds.items():
        new = stems.copy()
        new[0] = value * gain
        np.testing.assert_array_equal(new[1:], stems[1:])
        wet = room(new, 1.52, SEED + 7)
        if k == "original":
            scale = 0.89 / max(abs(source).max(), abs(wet).max(), abs(accompaniment).max())
            base = rms(wet)
            fixed = save("piano", accompaniment * scale)
        wave = save(k, wet * scale)
        solo = save(k + "-solo", (wet - accompaniment) * scale)
        measurements = measure(value, starts)
        stats[k] = {
            "wave": wave,
            "solo": solo,
            "relative_db": float(20 * np.log10(rms(wet) / base)),
            "boundary_db": np.median(measurements[:, 0, :], axis=0).tolist(),
            "max_peak": float(abs(wet * scale).max()),
        }
        print(k, wave, round(stats[k]["relative_db"], 3), round(stats[k]["boundary_db"][18], 2))
    if stats["original"]["wave"] != BASE:
        raise ValueError("The previous mix changed")
    if (OUT / "comparison/comparison.json").is_file():
        prior = json.loads((OUT / "comparison/comparison.json").read_text())
        if prior["piano"] != fixed or prior["midi"] != sha(MIDI):
            raise ValueError("The accompaniment or MIDI changed")
    record = {
        "piano": fixed,
        "midi": sha(MIDI),
        "bank": sha(TRANSITIONS),
        "draws": used,
        "columns": ["note", "sample", "radius"],
        "joins": report,
        "variants": stats,
        "melody": [[n["pitch"], n["start"], n["hold"]] for n in line],
    }
    dump(DEST / "report.json", record)
    print(
        "Joins",
        len(report),
        "notes",
        len(used),
        "changed region",
        sum(v[2] * 2 for v in report) / len(sounds["original"]),
    )


if __name__ == "__main__":
    play()
