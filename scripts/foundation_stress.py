"""Five-minute synthetic CPU smoke test for the waveform-and-attacks API."""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from experiments.foundation import load, revise
from symphony.score import Attack, Chair

RATE = 8000


def pattern(path):
    notes = []
    t = np.arange(RATE // 2) / RATE
    envelope = np.clip(80 * t, 0, 1) * np.clip(30 * (0.46 - t), 0, 1)
    with sf.SoundFile(path, mode="w", samplerate=RATE, channels=2) as output:
        for i in range(600):
            root = (36, 38, 40, 41, 43, 41, 40, 38)[i % 8]
            sound = np.zeros((len(t), 2))
            for section, interval in ((11, 0), (10, 12), (9, 19), (8, 28), (0, 36), (3, 12)):
                pitch = root + interval
                hz = 440 * np.exp2((pitch - 69) / 12)
                tone = sum(0.035 * np.sin(h * 2 * np.pi * hz * t) / h for h in range(1, 5))
                sound += tone[:, None] * np.array([0.85, 1.0] if section % 2 else [1, 0.75])
                notes.append(Attack(0.5 * i, 0.5 * i + 0.42, pitch, Chair(section), 75, 0.9, 0.65))
            output.write(sound * envelope[:, None])
    return tuple(notes)


def stress(path, digest):
    model = load(path, digest)
    parent = Path("runs/foundation")
    parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=parent) as tmp:
        audio = Path(tmp) / "mixture.wav"
        notes = pattern(audio)
        start = time.monotonic()
        result = revise(audio, notes, model)
        elapsed = time.monotonic() - start

    def fixed(events):
        return sorted((e.start, e.pitch, e.part) for e in events if e.part not in (10, 11))

    if fixed(result) != fixed(notes):
        raise ValueError("An unrelated part changed")
    print("Attacks", len(notes), "to", len(result), "in", round(elapsed, 3), "seconds")
    status = Path("/proc/self/status")
    if status.exists():
        print(next(line for line in status.read_text().splitlines() if line.startswith("VmHWM")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("digest")
    args = p.parse_args()
    stress(args.model, args.digest)
