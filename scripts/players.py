"""Controlled player substitution. Fit an exposed phrase, then freeze and replay."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from inverse.ensemble import Library, Note, Player

CHAIR = "Violin I"
SPLIT = 2.0
SECONDS = 8.0


def session():
    players = {
        CHAIR: Player("Violin", vibrato_cents=11),
        "Violin II": Player("Violin", detune_cents=-3, vibrato_hz=6, vibrato_cents=9),
        "Viola": Player("Viola", vibrato_cents=8),
        "Cello": Player("Cello", vibrato_hz=4.8, vibrato_cents=7),
        "Oboe": Player("Oboe", detune_cents=2, vibrato_cents=4),
        "Clarinet": Player("Clarinet", detune_cents=-2),
        "Horn": Player("Horn"),
        "Trombone": Player("Trombone", detune_cents=1),
    }
    # Exposed attacks use different pitches from the later violin line.
    notes = [
        Note(CHAIR, 67, 0.08, 0.54, 74),
        Note(CHAIR, 71, 0.73, 0.38, 70),
        Note(CHAIR, 74, 1.21, 0.56, 80),
    ]
    lines = {
        CHAIR: [79, 78, 76, 81, 79, 76, 78, 79],
        "Violin II": [71, 74, 72, 72, 71, 72, 74, 71],
        "Viola": [62, 62, 64, 64, 62, 60, 62, 62],
        "Cello": [43, 42, 40, 45, 47, 48, 50, 43],
        "Oboe": [None, None, 67, 69, 67, 64, 66, 67],
        "Clarinet": [None, 69, 67, 64, 62, 67, 69, 67],
        "Horn": [55, None, 55, 57, 55, None, 57, 55],
        "Trombone": [None, None, None, 45, 47, 48, 50, 43],
    }
    for chair, line in lines.items():
        for i, pitch in enumerate(line):
            if pitch is None:
                continue
            velocity = (90 if chair == CHAIR else 58) + (3 if i % 2 == 0 else -2)
            notes.append(
                Note(
                    chair, pitch, SPLIT + 0.7 * i, 0.65, velocity, "accent" if i == 0 else "normal"
                )
            )
    return tuple(notes), players


def errors(target, prediction):
    """Normalized squared sample and Fourier magnitude errors, equally weighted."""

    def relative(y, x):
        return float(np.sum((y - x) ** 2) / max(np.sum(y**2), 1e-12))

    target = np.asarray(target, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    pcm = relative(target, prediction)
    fft = relative(abs(np.fft.rfft(target)), abs(np.fft.rfft(prediction)))
    return {"waveform": pcm, "spectrum": fft, "mean": (pcm + fft) / 2}


def fit_tilt(library, phrase, player, target):
    """Only the isolated prefix enters this search. The written notes are known."""
    duration = len(target) / library.sample_rate
    trace = []
    for slope in range(-6, 7):
        trial = replace(player, tilt_db_per_octave=slope)
        audio = library.render(phrase, {CHAIR: trial}, duration)[CHAIR]
        trace.append({"tilt_db_per_octave": slope, **errors(target, audio)})
    best = min(trace, key=lambda row: row["mean"])
    return replace(player, tilt_db_per_octave=best["tilt_db_per_octave"]), trace


def run(library, out):
    notes, players = session()
    split = int(SPLIT * library.sample_rate)
    out.mkdir(parents=True, exist_ok=True)
    target = players | {CHAIR: replace(players[CHAIR], tilt_db_per_octave=3.4)}
    hidden = library.render(notes, target, SECONDS)
    mixture = sum(hidden.values())
    phrase = [n for n in notes if n.start_s < SPLIT]
    learned, trace = fit_tilt(library, phrase, players[CHAIR], mixture[:split])
    fitted = players | {CHAIR: learned}
    settings = {"shared": players, "target": target, "adapted": fitted}
    scorefile = out / "score.json"
    scorefile.write_text(json.dumps([asdict(n) for n in notes], indent=2) + "\n")
    report = {
        "library": library.metadata(),
        "split_seconds": SPLIT,
        "seconds": SECONDS,
        "chair": CHAIR,
        "calibration": trace,
        "held_out": {},
    }
    for label, ensemble in settings.items():
        config = out / (label + ".json")
        config.write_text(json.dumps({k: asdict(p) for k, p in ensemble.items()}, indent=2) + "\n")
        stems = library.render(notes, ensemble, SECONDS)
        if any(not np.array_equal(stems[k], v) for k, v in hidden.items() if k != CHAIR):
            raise RuntimeError("Substitution changed another player")
        audio = sum(stems.values())
        sf.write(out / (label + ".wav"), audio, library.sample_rate, subtype="FLOAT")
        if label != "target":
            report["held_out"][label] = errors(mixture[split:], audio[split:])
    # Round-trip both the immutable score and the independent player controls.
    restored = [Note(**n) for n in json.loads(scorefile.read_text())]
    cast = {k: Player(**v) for k, v in json.loads((out / "adapted.json").read_text()).items()}
    replay = sum(library.render(restored, cast, SECONDS).values())
    recorded, sr = sf.read(out / "adapted.wav", dtype="float32")
    if sr != library.sample_rate or not np.array_equal(replay, recorded):
        raise RuntimeError("Saved state did not reproduce the waveform")
    report["exact_replay"] = True
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Violin I tilt estimate (dB/octave)", learned.tilt_db_per_octave)
    print("Held-out mixture errors", report["held_out"])
    print("Verified unchanged companion stems and exact replay in", out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiles", type=Path, help="Local instrument profiles from inverse.instruments"
    )
    parser.add_argument("-o", "--output", type=Path, default=Path("outputs/players"))
    args = parser.parse_args()
    run(Library(args.profiles), args.output)
