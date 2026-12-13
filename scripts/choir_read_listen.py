"""Generate a private SATB listening excerpt from sealed note events alone."""

import argparse
import base64
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.cantabile import Cantabile, Line
from experiments.cantabile.events import Tone
from experiments.cantabile.play import DEFAULT
from experiments.choir_read import ROLES
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.performance import RoomConfig

from .choir_read_forecast import DEST, NAMES, performance
from .duet_data import dump

PLAY = Path("outputs/choir-read/listen")
PAGE = Path("experiments/choir_read/listen.html")
RATE = 24000
TAIL = 2.7
SEED = 632
COUNT = 3


def clip(events, begin, end):
    """Preserve both dynamics at the original or clipped boundaries."""
    result = []
    for a, b, pitch, role, confidence, v, w in events:
        start, stop = max(begin, a), min(end, b)
        if stop - start < 1e-6:
            continue
        attack, release = np.interp([start, stop], [a, b], [v, w])
        result.append(
            (
                start - begin,
                stop - begin,
                int(pitch),
                int(role),
                float(confidence),
                round(float(attack)),
                round(float(release)),
            )
        )
    return sorted(result)


def play(job):
    active, rows, duration = job
    lines = []
    for j, key in enumerate(ROLES):
        tones = [Tone(a, b, p, "a", v, w) for a, b, p, r, _, v, w in rows if active == r == j]
        lines.append(Line(key, tones))
    voice = Cantabile(sample_rate=RATE)
    room = RoomConfig(wet=0.25, early_level=0.16, rt60_low_s=2.1, rt60_mid_s=1.85, rt60_high_s=1.3)
    return voice.choir(lines, counts=COUNT, seconds=duration, seed=SEED, room=room)


def confirm(root, seal):
    """Check only the recorded decisions. The playback process never reads an input recording."""
    receipt = root / "seal.json"
    freeze = root / "freeze.json"
    if file_sha256(receipt) != seal:
        raise ValueError("Unverified prediction receipt")
    record = json.loads(receipt.read_text())
    if file_sha256(freeze) != record["freeze"]:
        raise ValueError("Forecast inputs changed")
    key = json.loads(freeze.read_text())["settings"]["audio"]
    folder = root / "predictions" / key
    inputs = [folder / "reading.json", folder / "evidence.npz"]
    if any(file_sha256(p) != record["outputs"][str(p)] for p in inputs):
        raise ValueError("Changed preview choice or decisions")
    return [*inputs, receipt, freeze]


def run(root, seal, dest, workers):
    inputs = confirm(root, seal)
    settings = json.loads(inputs[0].read_text())
    begin, end = settings["preview"]
    with np.load(inputs[1], allow_pickle=False) as data:
        rows = clip(data["events"], begin, end)
    if not rows:
        raise ValueError("The chosen passage has no pitched events")
    duration = end - begin + TAIL
    inputs.extend(
        [
            PAGE,
            DEFAULT,
            Path("scripts/choir_read_listen.py"),
            Path("scripts/choir_read_forecast.py"),
            Path("scripts/duet_data.py"),
            Path("experiments/provenance/__init__.py"),
            Path("experiments/choir_read/__init__.py"),
            *(
                Path("experiments/cantabile") / (n + ".py")
                for n in ("__init__", "voice", "phrase", "events", "play", "room", "oscillator")
            ),
            *sorted(Path("symphony/performance").glob("*.py")),
        ]
    )
    waves = [dest / (s + ".wav") for s in ROLES]
    output = [dest / k for k in ("choir.wav", "excerpt.mid", "index.html", "excerpt.json")]
    stamp = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[*waves, *output],
        settings={
            "prediction": seal,
            "sample_rate": RATE,
            "seed": SEED,
            "members": COUNT,
            "tail": TAIL,
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        audio = np.stack(list(pool.map(play, [(i, rows, duration) for i in range(4)])))
    bound = np.abs(audio).sum(0).max()
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("Invalid rendered sound")
    audio *= 0.94 / bound
    for p, sound in zip(waves, audio, strict=True):
        sf.write(p, sound, RATE, subtype="PCM_16")
    sf.write(output[0], audio.sum(0), RATE, subtype="PCM_16")
    performance(rows, output[1])
    summary = {
        "begin": begin,
        "length": end - begin,
        "duration": duration,
        "events": rows,
        "parts": NAMES,
        "members": COUNT,
        "rate": RATE,
    }
    dump(output[3], summary)
    sources = [base64.b64encode(p.read_bytes()).decode("ascii") for p in waves]
    output[2].write_text(
        PAGE.read_text()
        .replace("__NOTES__", json.dumps(summary))
        .replace("__SOUND__", json.dumps(sources))
    )
    h = stamp.seal()
    verify_run(Path.cwd(), dest, h)
    print("Audition", h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=PLAY)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    args = p.parse_args()
    run(args.root, args.seal, args.out, args.workers)
