"""Public note controls and, separately, anonymous waveform evaluation for the Bach panel."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .fetch import download

ROOT = Path("runs/phrase")
OUT = Path("outputs/phrase")
LABELS = ROOT / "controls"
AUDIO = ROOT / "targets"
WORKS = {
    "BWV1006": ("2186", "2191"),
    "BWV1001": ("2241", "2242", "2243", "2244"),
    "BWV1002": ("2288", "2289", "2659"),
}
IDS = tuple(k for v in WORKS.values() for k in v)
HORIZON = 90
SR = 44100
REVISION = "15078b3037afe83bdcacb9cea14232e4debffd2b"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(f, obj):
    f.parent.mkdir(exist_ok=True, parents=True)
    f.write_text(
        json.dumps(obj, sort_keys=True, allow_nan=False, indent=2, default=lambda v: v.item())
        + "\n"
    )


def get(key, suffix, dest, span=None):
    if key not in IDS:
        raise ValueError("Unknown solo")
    partition = "test" if key == "2191" else "train"
    url = f"https://huggingface.co/datasets/DreamyWanderer/MusicNet/resolve/{REVISION}/data/{partition}/{key}.{suffix}"
    return download(url, dest / f"{key}.{suffix}", span=span)


def control(key):
    return get(key, "csv", LABELS)


def events(key):
    with (LABELS / f"{key}.csv").open() as f:
        rows = [
            (int(a["start_time"]) / SR, int(a["end_time"]) / SR, int(a["note"]))
            for a in csv.DictReader(f)
            if int(a["start_time"]) < SR * HORIZON
        ]
    if not rows or min(b - a for a, b, p in rows) < 0:
        raise ValueError("Unexpected labels")
    return np.array(sorted(rows))


def prepare():
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(control, IDS))
    write(ROOT / "labels.json", {f.stem: sha(f) for f in paths})


if __name__ == "__main__":
    prepare()
