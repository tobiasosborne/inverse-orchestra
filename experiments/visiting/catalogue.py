"""Declared calibration spans, guard bands and future measurement intervals."""

import re
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from experiments.provenance import file_sha256

from .model import RATE

ROOT = Path("runs/visiting")
PROFILES = ROOT / "profiles"
FORECAST = Path("outputs/visiting/first")
PROTOCOL = Path("benchmarks/visiting.md")
PAIRS = ("amsterdam", "dupage")
TRAIN = {"amsterdam": 120, "dupage": 144}
DEV = {"amsterdam": (126, 156), "dupage": (150, 186)}
RESERVED = {"amsterdam": (162, 234), "dupage": (198, 282)}
ANDANTE = (45, 132, 220, 308, 397, 485)
LENGTH = 12
PREROLL = 4


def materials(piece, take):
    if take not in PAIRS:
        raise ValueError("Unknown concert")
    if piece == "aria":
        return Path(f"outputs/aria/original/{take}.wav"), Path(
            f"outputs/aria/editions/{take}/combined/ledger.json"
        )
    if piece != "andante":
        raise ValueError("Unknown movement")
    if take == "amsterdam":
        return Path("runs/concert/andante/performance.wav"), Path(
            "outputs/concert/eighths/ledger.json"
        )
    return Path("data/mahler/2.mp3"), Path("outputs/movement/andante-eighths/ledger.json")


def checked(path):
    identity = dict(re.findall(r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", PROTOCOL.read_text()))
    if file_sha256(path) != identity[str(path)]:
        raise ValueError(f"Different source at {path}")
    return path


def read(path, start, end):
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        if not (0 <= start < end <= len(f) / sr and f.channels == 2):
            raise ValueError("Invalid concert interval")
        f.seek(int(start * sr))
        data = f.read(int((end - start) * sr), dtype="float32", always_2d=True)
    y = data if sr == RATE else soxr.resample(data, sr, RATE)
    if y.shape != ((end - start) * RATE, 2) or not np.isfinite(y).all():
        raise ValueError("Invalid pressure")
    return y


def intervals(dev=False):
    for take in PAIRS:
        lo, hi = (DEV if dev else RESERVED)[take]
        for start in range(lo, hi - LENGTH + 1, LENGTH):
            yield "aria", take, start
        if not dev:
            for start in ANDANTE:
                yield "andante", take, start


def models():
    return [
        Path(name)
        for name in (
            "runs/colours/bank/pitched.npz",
            "runs/colours/bank/drums.npz",
            "runs/cantabile/bank/voice.npz",
        )
    ]


def sources():
    return [
        *[
            Path("experiments/visiting") / f"{m}.py"
            for m in ("model", "features", "catalogue", "fit", "play", "variants")
        ],
        *[
            p
            for package in (
                "experiments/cantabile",
                "experiments/colours",
                "experiments/library",
                "symphony/performance",
            )
            for p in Path(package).glob("*.py")
        ],
        Path("symphony/score.py"),
        Path("orchestra/parts.py"),
        Path("experiments/soloist/colour.py"),
        PROTOCOL,
    ]
