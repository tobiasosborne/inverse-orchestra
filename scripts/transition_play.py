"""Render a violin and piano score with only the violin joins varied."""

import argparse
import json
from pathlib import Path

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


def play(midi=MIDI, dest=DEST, *, study=True, bank_path=BANK):
    torch.set_num_threads(2)
    performer = renderer()
    with np.load(bank_path) as bank:
        players = dict(bank)
    notes, step = events(midi)
    if not any(n[0] == 0 for n in notes):
        raise ValueError("This comparison needs violin notes")
    plan = [(bar / 24, ratio, offset) for bar, ratio, offset in DIRECTION] if study else None
    stems, trace = dry(players, notes, step, plan)
    line = [n for n in trace if n["part"] == 0]
    score = nominal(notes, line)
    sounds, report, used = render(performer, score, line, stems.shape[1], load())
    source = room(stems, 1.52, SEED + 7)
    piano = stems.copy()
    piano[0] = 0
    accompaniment = room(piano, 1.52, SEED + 7)
    gain = rms(stems[0]) / rms(sounds["original"])
    dest.mkdir(parents=True, exist_ok=True)
    stats = {}
    starts = score[[row[0] for row in report], 0]

    def save(key, x):
        if not np.isfinite(x).all() or abs(x).max() >= 1:
            raise ValueError("Invalid signal or insufficient headroom")
        f = dest / (key + ".wav")
        sf.write(f, x, RATE, subtype="PCM_24")
        return sha(f)

    mixes = {}
    for k, value in sounds.items():
        new = stems.copy()
        new[0] = value * gain
        np.testing.assert_array_equal(new[1:], stems[1:])
        mixes[k] = room(new, 1.52, SEED + 7)
    reference = mixes["original"]
    peak = max(abs(source).max(), abs(reference).max(), abs(accompaniment).max())
    if not study:
        # Keep identical master gain even on a different score with louder joins.
        peak = max(
            peak,
            *(np.max(abs(m)) for m in mixes.values()),
            *(np.max(abs(m - accompaniment)) for m in mixes.values()),
        )
    scale = 0.89 / max(1e-8, peak)
    base = rms(reference)
    fixed = save("piano", accompaniment * scale)
    for k, wet in mixes.items():
        value = sounds[k]
        wave = save(k, wet * scale)
        solo = save(k + "-solo", (wet - accompaniment) * scale)
        measurements = measure(value, starts)
        stats[k] = {
            "wave": wave,
            "solo": solo,
            "relative_db": float(20 * np.log10(rms(wet) / base)),
            "boundary_db": np.median(measurements[:, 0, :], axis=0).tolist()
            if len(starts)
            else None,
            "max_peak": float(abs(wet * scale).max()),
        }
        print(
            k,
            wave,
            round(stats[k]["relative_db"], 3),
            round(stats[k]["boundary_db"][18], 2) if len(starts) else "no joins",
        )
    if study and stats["original"]["wave"] != BASE:
        raise ValueError("The previous mix changed")
    if study and (OUT / "comparison/comparison.json").is_file():
        prior = json.loads((OUT / "comparison/comparison.json").read_text())
        if prior["piano"] != fixed or prior["midi"] != sha(MIDI):
            raise ValueError("The accompaniment or MIDI changed")
    record = {
        "piano": fixed,
        "midi": sha(midi),
        "player_bank": sha(bank_path),
        "bank": sha(TRANSITIONS),
        "draws": used,
        "columns": ["note", "sample", "radius"],
        "joins": report,
        "variants": stats,
        "melody": [[n["pitch"], n["start"], n["hold"]] for n in line],
    }
    dump(dest / "report.json", record)
    print(
        "Joins",
        len(report),
        "notes",
        len(used),
        "changed region",
        sum(v[2] * 2 for v in report) / len(sounds["original"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midi", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bank", type=Path, default=BANK)
    args = parser.parse_args()
    study = args.midi is None and args.bank == BANK
    if not study and not args.out:
        parser.error("Use --out to keep the Night Ferry comparison intact")
    if args.out and args.out.resolve() == DEST.resolve() and not study:
        parser.error("Choose another output directory")
    if args.out is not None and args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose an empty output directory")
    play(args.midi or MIDI, args.out or DEST, study=study, bank_path=args.bank)
