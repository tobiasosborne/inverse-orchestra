"""Measure absolute score coordinates after sealing the MusicNet written predictions."""

import csv
import json
from collections import Counter
from itertools import accumulate
from pathlib import Path

import numpy as np

from .duet_data import dump, sha
from .duet_metrics import summary
from .duet_written import symbolic
from .external_duet import OUT, ROOT, SECONDS, SR, catalogue, panel
from .external_duet_grade import PROGRAMS, average, paired
from .metre_external import DEST, READERS, check

# Durations in 24ths of a quarter. MusicNet end_beat is a length in
# the source MIDI, often shorter than the printed value even for plain notes.
TICKS = {
    "Whole": 96,
    "Half": 48,
    "Quarter": 24,
    "Eighth": 12,
    "Sixteenth": 6,
    "Thirty Second": 3,
    "Triplet": 8,
    "Triplet Sixteenth": 4,
    "Triplet Thirty Second": 2,
    "Triplet Sixty Fourth": 1,
    "Dotted Half": 72,
    "Dotted Quarter": 36,
    "Dotted Eighth": 18,
    "Dotted Sixteenth": 9,
    "Tied Quarter-Sixteenth": 30,
    "Tied Quarter-Thirty Second": 27,
}
METRICS = ("onset", "named", "clock", "span")


def tick(quarter):
    """Keep off-grid labels in the denominator, allowing only for decimal storage."""
    value = quarter * 24
    return round(value) if abs(value - round(value)) <= 0.005 * 24 + 1e-10 else None


def reference(file):
    notes, times, beats, gates = [], [], [], []
    with file.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            sample = int(row["start_time"])
            if not 0 <= sample < SR * SECONDS:
                continue
            times.append(sample / SR)
            beats.append(float(row["start_beat"]))
            duration = TICKS.get(row["note_value"])
            if duration is not None:
                gates.append(float(row["end_beat"]) * 24 / duration)
            notes.append(
                (PROGRAMS[int(row["instrument"])], int(row["note"]), tick(beats[-1]), duration)
            )
    if not notes or not gates or np.any(np.diff(times) < 0):
        raise ValueError("Missing or unordered MusicNet labels")
    audit = {
        "attacks": len(notes),
        "first_beat": beats[0],
        "off_grid": sum(note[2] is None for note in notes),
        "unknown_value": sum(note[3] is None for note in notes),
        "median_length_ratio": float(np.median(gates)),
    }
    return notes, np.array(times), np.array(beats), audit


def estimate(file):
    events, bars, _, _ = symbolic(file)
    origins = {
        k: list(accumulate((length for _, length in grid), initial=0)) for k, grid in bars.items()
    }
    notes = [
        (player, pitch, tick(origins[player][j] + onset), tick(length))
        for player, j, onset, pitch, length, *_ in events
    ]
    if any(n[2] is None or n[3] is None for n in notes):
        raise ValueError("Unrepresentable exported note")
    return notes


def match(truth, predicted, columns):
    a, b = [Counter(row[:columns] for row in group) for group in (truth, predicted)]
    return summary((a & b).total(), b.total(), a.total())


def clock_error(record, times, beats):
    """Read the fixed score clock at the labeled attacks, extrapolating at the boundaries."""
    pulses = np.array(record["times"])
    index = np.searchsorted(pulses, times, side="right") - 1
    index = index.clip(0, len(pulses) - 2)
    fraction = (times - pulses[index]) / np.diff(pulses)[index]
    return (index + fraction) * record["quarters"] - beats


def scores(dest, truth, times, beats):
    record = json.loads((dest / "ledger.json").read_text())
    failed = "failure" in record
    notes = [] if failed else estimate(dest / "score.musicxml")
    errors = None if failed else clock_error(record, times, beats)
    # Additional diagnostic after inspecting the schema. Consecutive windows
    # compare elapsed score time without moving the predicted origin.
    distinct = np.unique(times, return_index=True)[1]
    end = np.searchsorted(times, times[distinct] + 4)
    eligible = end < len(times)
    spans = int(eligible.sum())
    if failed:
        hits = stable = 0
    else:
        hits = np.sum(abs(errors) <= 0.125)
        stable = np.sum(abs(errors[end[eligible]] - errors[distinct[eligible]]) <= 0.125)
    return {
        "onset": match(truth, notes, 3),
        "named": match(truth, notes, 4),
        "clock": summary(hits, len(times), len(times)),
        "span": summary(stable, spans, spans),
        "failure": record.get("failure"),
        "meter": record.get("meter"),
    }


def grade():
    frozen = check()
    original = json.loads((OUT / "results.json").read_text())
    if original["seal"] != frozen["fusion"]:
        raise ValueError("Earlier audio grade references a different performance seal")
    hashes = {e["audio"]: e["reference"] for e in original["entries"]}
    meta = catalogue()
    entries = []
    for key, row in panel().items():
        name = row["id"]
        path = ROOT / "grading" / (name + ".csv")
        if sha(path) != hashes[key]:
            raise ValueError("Changed MusicNet annotations")
        truth, times, beats, audit = reference(path)
        results = {arm: scores(DEST / arm / key, truth, times, beats) for arm in READERS}
        entries.append(
            {
                **meta[name],
                "id": name,
                "audio": key,
                "reference": hashes[key],
                "audit": audit,
                "scores": results,
            }
        )
    overall = {arm: {m: average(entries, arm, m) for m in METRICS} for arm in READERS}
    report = {
        "status": "transfer on previously opened MusicNet audio panel",
        "entries": entries,
        "overall": overall,
        "change": {
            m: paired(overall["metre"][m]["by_work"], overall["original"][m]["by_work"])
            for m in METRICS
        },
        "script": sha(Path(__file__)),
        "seal": sha(DEST / "seal.json"),
    }
    file = DEST / "results.json"
    if file.exists() and json.loads(file.read_text()) != report:
        raise ValueError("Preserve earlier transfer scores")
    dump(file, report)
    for arm, metrics in overall.items():
        print(arm, *(f"{m} {100 * metrics[m]['mean']:.2f}" for m in METRICS))
    print("Paired onset change", report["change"]["onset"])
    print("Results", sha(file))


if __name__ == "__main__":
    grade()
