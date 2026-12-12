"""Fit gap spectra separately and audition the performance with optional player sounds."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict

import numpy as np
import soundfile as sf

from experiments.gestures import Air, calibrate, gestures, rms
from experiments.perform import PARTS, RATE, dry_stems, read_midi, room

from .wind_play import DIRECTION, ROOT

OUT = ROOT / "gestures"
# Artistic balance relative to the calibration estimates, in dB.
TRIM = {"breath": 6.0, "attack": 3.0, "action": 5.0}
SEED = 617
HALL = 1.55


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, record):
    path.write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")


def fit():
    # Keep code that reads/calibrates from recordings out of the replay process.
    from .wind_fit import JAN, SONGS, TRACKS, material

    material()
    manifest = json.loads((ROOT / "fit.json").read_text())
    profiles = {}
    for part, track in zip(PARTS, TRACKS, strict=True):
        source = SONGS / JAN / "tracks_normalized" / (track + ".wav")
        anno = SONGS / JAN / "annotations" / (track + "_notes.csv")
        entry = manifest["inputs"][part]
        if sha(source) != entry["audio"] or sha(anno) != entry["measurements"]:
            raise ValueError(f"Different calibration take for {part}")
        with anno.open() as f:
            notes = [(float(row["TIME"]), float(row["DURATION"])) for row in csv.DictReader(f)]
        x, r = sf.read(source)
        if r != RATE or x.ndim != 1:
            raise ValueError("Expected 44.1 kHz mono")
        profiles[part] = asdict(calibrate(x, notes))
    OUT.mkdir(exist_ok=True, parents=True)
    write(OUT / "air.json", {"bank": manifest["weights"], "profiles": profiles})


def render():
    model = json.loads((OUT / "air.json").read_text())
    profiles = {name: Air(**spec) for name, spec in model["profiles"].items()}
    bank = ROOT / "winds.npz"
    if sha(bank) != model["bank"]:
        raise ValueError("Wrong bank for the gap profiles")
    midi = ROOT / "night-ferry.mid"
    events, seconds = read_midi(midi)
    direction = [(bar / 24, ratio, offset) for bar, ratio, offset in DIRECTION]
    with np.load(bank, allow_pickle=False) as archive:
        stems, ledger = dry_stems(dict(archive), events, seconds, direction, SEED)
    wet = room(stems, HALL, SEED + 200)
    scale = 0.91 / max(abs(wet).max(), 1e-10)
    base = wet * scale
    layers, trace = gestures(ledger, profiles, stems, SEED + 400)
    details = {
        k: room(v, HALL, SEED + 200) * scale * 10 ** (TRIM[k] / 20) for k, v in layers.items()
    }
    difference = sum(details.values())
    mixed = base + difference
    signals = {"baseline": base, "night-ferry": mixed, **details, "details": difference}
    # Leave all layers on the same gain scale. Only the audition copy is lifted.
    if max(abs(x).max() for x in signals.values()) >= 1:
        raise ValueError("Peak exceeds the available playback headroom")
    for key, x in signals.items():
        sf.write(OUT / (key + ".wav"), x, RATE, subtype="PCM_24")
    sf.write(
        OUT / "details-boosted.wav",
        difference * (0.62 / abs(difference).max()),
        RATE,
        subtype="PCM_24",
    )
    result = {
        "bank": sha(bank),
        "air": sha(OUT / "air.json"),
        "midi": sha(midi),
        "baseline": sha(OUT / "baseline.wav"),
        "wave": sha(OUT / "night-ferry.wav"),
        "trim_db": TRIM,
        "seed": SEED,
        "hall": HALL,
        "notes": len(ledger),
        "counts": dict(Counter(row[2] for row in trace)),
        "db_relative": {k: float(20 * np.log10(rms(v) / rms(base))) for k, v in signals.items()},
    }
    print(result, flush=True)
    write(
        OUT / "events.json",
        result
        | {
            "columns": ["part", "event_in_part", "sound", "start_sample", "samples"],
            "sounds": trace,
        },
    )
    original = ROOT / "night-ferry.json"
    if original.exists():
        first = json.loads(original.read_text())
        if result["baseline"] != first["wave"] or ledger != first["events"]:
            raise ValueError("The original performance changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "render"))
    {"fit": fit, "render": render}[parser.parse_args().step]()
