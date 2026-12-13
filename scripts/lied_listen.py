"""A local study of repeated attacks with fresh wordless and keyboard synthesis."""

import argparse
import base64
import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from experiments.lied.infer import DEFAULT, DIGEST
from experiments.lied.measure import Reference
from experiments.lied.study import Study
from experiments.provenance import file_sha256, verify_run
from scripts.lied_data import LEARN
from scripts.lied_fit import LEARNING_SEAL, host

RATE = 24000
CUTS = {"HU33": (14.0, 49.2), "SC06": (20.0, 59.2)}
TEMPLATE = Path("experiments/lied/listen.html")


def tone(key, hold, offset, keyboard=False):
    """Excite a synthetic vowel or a decaying, slightly stretched piano string."""
    sr = RATE
    rng = np.random.default_rng(round(1000 * offset) + 7919 * int(key))
    f = 440 * 2 ** ((key - 69) / 12)
    release = 0.38 if keyboard else 0.065
    t = np.arange(round((hold + release) * sr)) / sr
    partials = np.arange(1, min(36, int(7800 / f)) + 1)
    if keyboard:
        gain = 0.45 * partials**-1.22
        hz = partials * f * np.sqrt(1 + 0.00014 * partials**2)
        wave = np.zeros_like(t)
        for h, a, p in zip(hz, gain, partials, strict=True):
            decay = np.exp(-t * (1.9 + 0.20 * p + 0.0011 * f))
            angle = rng.uniform(-np.pi, np.pi)
            wave += (
                a
                * decay
                * (
                    np.sin(2 * np.pi * h * t + angle)
                    + 0.28 * np.sin(2 * np.pi * h * 1.001 * t + angle)
                )
            )
        rise = 0.004
    else:
        # A stationary open vowel, with vibrato that develops after an attack.
        hz = partials * f
        color = 0.30 + sum(
            amount * np.exp(-0.5 * ((hz - center) / width) ** 2)
            for center, width, amount in (
                (680, 126, 2.1),
                (1090, 190, 1.3),
                (2550, 220, 0.86),
                (3480, 310, 0.54),
            )
        )
        gain = color / partials**1.18
        gain /= (gain @ gain) ** 0.5
        phase = 2 * np.pi * (t + offset)
        vibrato = np.sin(5.35 * phase + 0.20 * np.sin(1.45 * phase))
        depth = 24 * (1 - np.exp(-np.maximum(0, t - 0.05) / 0.14))
        cents = depth * vibrato - 16 * np.exp(-t / 0.033)
        cycle = np.cumsum(f * 2 ** (cents / 1200)) * (2 * np.pi / sr)
        wave = sum(a * np.sin(p * cycle) for p, a in zip(partials, gain, strict=True))
        wave += 0.008 * rng.standard_normal(len(wave))
        wave *= 0.8 + 0.16 * np.sin(np.pi * np.minimum(1, t / hold)) + 0.025 * vibrato
        rise = min(0.034, 0.32 * hold)
    wave *= np.sin(np.clip(t / rise, 0, 1) * np.pi / 2) ** 2
    wave *= np.cos(np.clip((t - hold) / release, 0, 1) * np.pi / 2) ** 2
    wave[[0, -1]] = 0.0
    return wave


def excerpt(notes, start, stop):
    parts = []
    for onset, end, pitch, *_ in notes:
        a = max(0.0, onset - start)
        b = min(stop, end) - start
        if b > a:
            parts.append([float(a), float(b), int(pitch)])
    return parts


def play(rows, seconds, keyboard=False):
    bus = np.zeros(round(seconds * RATE), np.float64)
    for start, stop, key in rows:
        first = round(start * RATE)
        sound = tone(key, stop - start, start, keyboard)
        use = min(len(bus) - first, len(sound))
        bus[first : first + use] += sound[:use]
    # The same two quiet early reflections affect every voice.
    x = bus.copy()
    for delay, gain in ((0.046, 0.10), (0.091, 0.065), (0.152, 0.042)):
        index = round(delay * RATE)
        x[index:] += bus[:-index] * gain
    n = min(round(0.18 * RATE), len(x) // 2)
    fade = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    x[:n] *= fade
    x[-n:] *= fade[::-1]
    return x / max(1e-8, np.mean(x * x) ** 0.5)


def export_midi(rows, target):
    """A millisecond clock preserves the acoustic events without imposing a meter."""
    mid = mido.MidiFile(type=0, ticks_per_beat=500)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000))
    track.append(mido.Message("program_change", program=53))
    items = []
    for onset, release, pitch, _ in rows:
        items.extend([(round(onset * 1000), 1, int(pitch)), (round(release * 1000), 0, int(pitch))])
    tick = 0
    for when, on, key in sorted(items):
        track.append(
            mido.Message(
                "note_on" if on else "note_off",
                note=key,
                velocity=75 if on else 0,
                time=when - tick,
            )
        )
        tick = when
    mid.save(target)
    replay = mido.MidiFile(target)
    actual = []
    tick = 0
    for msg in replay.tracks[0]:
        tick += msg.time
        if msg.type in ("note_on", "note_off"):
            actual.append((tick, int(msg.type == "note_on"), msg.note))
    if actual != sorted(items) or replay.ticks_per_beat != 500:
        raise ValueError("MIDI changed the melody")


def encode(x):
    return base64.b64encode(np.rint(x * 32767).astype("<i2").tobytes()).decode("ascii")


def render(row, study, out):
    path = LEARN / "wav" / (row["wave"] + ".wav")
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    performance = row["performance"]
    methods = study.estimate(wave, sr)
    export_midi(methods["adapted"][2], out / f"{performance}.mid")
    reference = Reference.load(LEARN / "csv" / (row["notes"] + ".csv"))
    start, stop = CUTS[performance]
    seconds = stop - start
    notes = {k: excerpt(methods[k][2], start, stop) for k in ("original", "smooth", "adapted")}
    notes["reference"] = excerpt(reference.voice, start, stop)
    piano = excerpt(reference.piano, start, stop)
    voices = {k: play(rows, seconds) for k, rows in notes.items()}
    keys = 0.47 * play(piano, seconds, True)
    level = min(0.085, 0.88 / max(float(np.max(abs(v) + abs(keys))) for v in voices.values()))
    for name, x in (("voice", voices["adapted"]), ("duet", voices["adapted"] + keys)):
        sf.write(out / f"{performance}-{name}.wav", level * x, RATE, subtype="PCM_24")
    print(
        performance,
        "complete MIDI notes",
        len(methods["adapted"][2]),
        "excerpt",
        {k: len(v) for k, v in notes.items()},
    )
    return {
        "start": start,
        "seconds": seconds,
        "rows": notes,
        "keys": encode(level * keys),
        "parts": {k: encode(level * v) for k, v in voices.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/lied/village"))
    parser.add_argument("--bank", type=Path, default=DEFAULT)
    parser.add_argument("--digest", default=DIGEST)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    host(args.device)
    verify_run(Path.cwd(), LEARN, LEARNING_SEAL)
    args.out.mkdir(parents=True)
    study = Study(args.bank, args.digest, args.device, fits={})
    rows = [row for row in json.loads((LEARN / "pairs.json").read_text()) if row["song"] == 17]
    data = {row["performance"]: render(row, study, args.out) for row in rows}
    (args.out / "listen.html").write_text(
        TEMPLATE.read_text().replace("@@AUDIO@@", json.dumps(data, separators=(",", ":")))
    )
    files = {p.name: file_sha256(p) for p in args.out.iterdir()}
    (args.out / "receipt.json").write_text(
        json.dumps(
            {
                "sha256": files,
                "bank": args.digest,
                "device": args.device,
                "learning": LEARNING_SEAL,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print("Page", files["listen.html"])


if __name__ == "__main__":
    main()
