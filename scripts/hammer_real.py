"""Measure the synthetic piano's partials in independent, real duet performances."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from experiments.hammer.evidence import demodulate, pitches

from .bow_play import BANK
from .duet_data import AUDIO, dump, rows, sha
from .hammer_data import DATA, OUT

CACHE = DATA / "real"
RESULT = OUT / "adapt"


def measure(key):
    wav = AUDIO / (key + ".wav")
    if sha(wav) != key:
        raise ValueError("Changed audio")
    with np.load(BANK) as bank:
        freq = pitches(dict(bank))
    x, rate = sf.read(wav, always_2d=True)
    file = CACHE / (key + ".npy")
    z = demodulate(x.mean(1), rate, freq)
    np.save(file, z)
    return sha(file)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = sorted(r["sha256"] for role in ("train", "dev", "test") for r in rows(role))
    with ProcessPoolExecutor(6) as pool:
        hashes = dict(zip(keys, pool.map(measure, keys), strict=True))
    dump(CACHE / "inputs.json", {"timbre": sha(BANK), "files": hashes})


def read(key):
    path = CACHE / (key + ".npy")
    info = json.loads((CACHE / "inputs.json").read_text())
    if sha(path) != info["files"][key] or info["timbre"] != sha(BANK):
        raise ValueError("Changed evidence")
    return np.load(path)


if __name__ == "__main__":
    prepare()
