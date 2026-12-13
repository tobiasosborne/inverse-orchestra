"""One anonymous concert forecast from an audio file and signed acoustic caches only."""

import argparse
import csv
import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from experiments.aria.parts import panels
from experiments.aria.register import STEPS
from experiments.aria.solo import infer
from experiments.choir_read import ROLES
from experiments.choir_read.infer import PRIMARY, noteset, open_config, reader, transcribe
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import VIEWS, Views
from experiments.singing import FPS

from .choir_read_fit import configure
from .choir_read_round import CAL, code
from .choir_read_views import registered
from .duet_data import dump

DIGEST = "2a3606f1b7e05307ad5ddf924fd916d406d858c2b391f3be5807a73484152649"
REGISTER = "ab822abe25e64889a50f5f5cbd234511d0471d6779b46c8a0f8c6a3ec540752f"
DEST = Path("outputs/choir-read/concert")
NAMES = ("Soprano", "Alto", "Tenor", "Bass")
PREVIEW = 24


def excerpt(lines, events):
    """Select a simultaneous passage before any reference is opened."""
    n = lines.shape[-1]
    length = min(PREVIEW * FPS, n)
    density = (lines > 0).sum(axis=0)
    active = density / 4 + 0.6 * (density == 4)
    for a, b, _, _, confidence, *_ in events:
        active[round(a * FPS) : round(b * FPS)] += 0.12 * confidence
    active[1:] -= 0.40 * (lines[:, 1:] != lines[:, :-1]).sum(axis=0)
    area = np.r_[0, np.cumsum(active)]
    start = (area[length:] - area[:-length]).argmax()
    return float(start / FPS), float((start + length) / FPS)


def performance(events, dest):
    """Export a seconds-based performance. The file assumes no metrical reading."""
    song = mido.MidiFile(ticks_per_beat=1000)
    tempo = song.add_track()
    tempo.append(mido.MetaMessage("set_tempo", tempo=1000000))
    expected = []
    for role, name in enumerate(NAMES):
        track = song.add_track(name)
        track.append(mido.Message("program_change", program=52, channel=role))
        previous = 0
        for a, b, p, k, _, v, w in events:
            if k != role:
                continue
            u = max(previous, round(1000 * a))
            stop = max(u + 1, round(1000 * b))
            expected.append((role, int(p), u, stop))
            track.append(
                mido.Message(
                    "note_on", time=u - previous, note=int(p), velocity=int(v), channel=role
                )
            )
            track.append(
                mido.Message("note_off", time=stop - u, note=int(p), velocity=int(w), channel=role)
            )
            previous = stop
    song.save(dest)
    restored = []
    for tr in mido.MidiFile(dest).tracks[1:]:
        t = 0
        start = None
        for msg in tr:
            t += msg.time
            if msg.type == "note_on":
                if start is not None:
                    raise ValueError("Overlapping voice")
                start = (msg.channel, msg.note, t)
            if msg.type == "note_off":
                if start is None or start[:2] != (msg.channel, msg.note):
                    raise ValueError("Wrong note release")
                restored.append((*start, t))
                start = None
        if start is not None:
            raise ValueError("Missing release")
    if restored != expected:
        raise ValueError("Vocal MIDI changed")


def registers(root, digest, key):
    stamp = root / "seal.json"
    if file_sha256(stamp) != digest:
        raise ValueError("Unknown solo evidence")
    source = root / (key + ".npz")
    if file_sha256(source) != json.loads(stamp.read_text())["outputs"][str(source)]:
        raise ValueError("Stale register predictions")
    return source


def read_parts(cache, key, count):
    value = None
    available = 0
    for v in VIEWS:
        d = cache.load(v, key)
        if len(d["meta"]):
            current = panels([d], count)
            value = current if value is None else value + current
            available += 1
    if not available:
        raise ValueError("Missing instrumental evidence")
    return value / available


def run(args):
    config = open_config(args.config, args.digest)
    cache = Views(directory=args.cache)
    audio = args.audio
    key = file_sha256(audio)
    source = registers(args.register, args.register_seal, key)
    dest = args.out
    pred = dest / "predictions" / key
    inputs = [
        *code(),
        audio,
        source,
        args.register / "seal.json",
        args.config,
        *map(Path, config["weights"]),
        *(cache.path(v, key) for v in VIEWS),
        Path("scripts/models.sha256"),
        Path("scripts/choir_read_views.py"),
        Path("scripts/choir_read_forecast.py"),
        Path("experiments/sections/views.py"),
        Path("experiments/provenance/cache.py"),
        Path("experiments/lied/decode.py"),
        *(Path("experiments/aria") / (n + ".py") for n in ("parts", "register", "solo")),
    ]
    files = [pred / p for p in ("evidence.npz", "notes.csv", "voices.mid", "reading.json")]
    stamp = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=files,
        output_dirs=[pred],
        settings={
            "audio": key,
            "config": args.digest,
            "register": args.register_seal,
            "primary": PRIMARY,
            "timebase_hz": FPS,
            "roles": ROLES,
            "preview_seconds": PREVIEW,
        },
    )
    configure(args.device)
    wave, sr = sf.read(audio, dtype="float32", always_2d=True)
    count = (len(wave) * FPS + sr - 1) // sr
    parts = read_parts(cache, key, count)
    with np.load(source, allow_pickle=False) as data:
        shifted = np.stack([data[str(i)] for i in STEPS]).astype(np.float32)
    _, solo, _ = next(
        infer(shifted, parts, np.zeros_like(parts[0]), len(wave) / sr, methods=("solo",))
    )
    band = registered(shifted)
    del shifted
    result = transcribe(reader(config, args.device), wave, sr, parts, band, solo, config["cuts"])
    lines, events = result["lines"], result["events"]
    if not np.array_equal(noteset(lines), result[PRIMARY]):
        raise ValueError("Inconsistent performance")
    start, stop = excerpt(lines, events)
    pred.mkdir(parents=True)
    with files[0].open("xb") as f:
        np.savez_compressed(f, **result)
    with files[1].open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            ["start_s", "end_s", "concert_pitch", "section", "support", "velocity", "end_velocity"]
        )
        for a, b, p, r, s, v, w in events:
            out.writerow([a, b, int(p), ROLES[int(r)], s, int(v), int(w)])
    performance(events, files[2])
    dump(
        files[3],
        {
            "events": len(events),
            "frames": count,
            "seconds": len(wave) / sr,
            "sha256": key,
            "preview": [start, stop],
            "primary": PRIMARY,
            "sections": {k: int(sum(events[:, 3] == j)) for j, k in enumerate(ROLES)},
        },
    )
    h = stamp.seal()
    verify_run(Path.cwd(), dest, h)
    print("Concert", h, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument("--config", type=Path, default=CAL / "config.json")
    p.add_argument("--digest", default=DIGEST)
    p.add_argument("--cache", type=Path, default=Path("runs/sections/acoustic"))
    p.add_argument("--register", type=Path, default=Path("runs/aria/register"))
    p.add_argument("--register-seal", default=REGISTER)
    p.add_argument("--out", type=Path, default=DEST)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    run(p.parse_args())
