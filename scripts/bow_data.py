"""Isolated violin measurements for training, with development examples for diagnostics."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from experiments.bow.analysis import RATE, extract

from .bow_phrase import ROOT
from .duet_data import DEV, directory, member, sha, split
from .duet_reference import violin


def measure(arg):
    track, path = arg
    x, r = sf.read(path)
    if r != RATE or x.ndim != 1:
        raise ValueError("Expected 44.1 kHz mono violin")
    notes = DEV / (track + "_notes_VN.csv")
    annotated = np.array(violin(notes))
    samples = extract(x, annotated)
    print(track, len(annotated), len(np.unique(samples[:, 0])), len(samples), flush=True)
    np.savez_compressed(
        ROOT / "frames" / (track + ".npz"), frames=samples, sha256=sha(path), labels=sha(notes)
    )


def prepare():
    (ROOT / "frames").mkdir(parents=True, exist_ok=True)
    index = directory()
    tasks = []
    for i in range(1, 21):
        if split(i) == "test":
            continue
        key = f"{i:02d}"
        name = key + "_VN_dry.wav"
        path = DEV / name if split(i) == "train" else ROOT / "validation" / name
        member(index["KRAISLER/performance_wav/" + name], path)
        tasks.append((key, path))
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(measure, tasks))


if __name__ == "__main__":
    prepare()
