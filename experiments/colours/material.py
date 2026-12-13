"""Public CC0 material. Recordings are only read during fitting or grading."""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import butter, sosfiltfilt

from experiments.provenance import file_sha256

ROOT = Path("runs/colours")
MANIFEST = Path("benchmarks/colours-sources.json")
RATE = 24000


@dataclass(frozen=True)
class Recording:
    source: str
    path: str
    sha256: str
    instrument: str
    pitch: int | None
    velocity: int
    split: str

    @property
    def short(self):
        return "/Stac/" in self.path

    @property
    def local(self):
        return ROOT / "sources" / self.source / Path(self.path).name


def recordings(training):
    data = json.loads(MANIFEST.read_text())
    rows = [Recording(*entry) for entry in data["rows"]]
    return [
        r for r in rows if r.split not in ("pilot", "excluded") and (r.split == "train") == training
    ]


def acquire(recording):
    out = recording.local
    if not out.is_file():
        revisions = json.loads(MANIFEST.read_text())["revisions"]
        name = "VSCO-2-CE" if recording.source == "piccolo" else "VCSL"
        url = f"https://raw.githubusercontent.com/sgossner/{name}/{revisions[name]}/{quote(recording.path)}"
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".partial")
        subprocess.run(["curl", "-fsSL", "--retry", "4", url, "-o", temp], check=True)
        if file_sha256(temp) != recording.sha256:
            raise ValueError(f"Checksum failure for {out}")
        temp.replace(out)
    if file_sha256(out) != recording.sha256:
        raise ValueError(f"Recording changed: {out}")
    return out


def trim(x):
    """Align the acoustic onset using a common local RMS rule."""
    step = RATE // 500
    levels = np.mean(x[: len(x) // step * step].reshape(-1, step) ** 2, axis=1)
    if not len(levels) or levels.max() < 1e-14:
        raise ValueError("No active samples")
    start = np.flatnonzero(levels > levels.max() * 0.04**2)[0]
    return x[max(0, start - 1) * step :]


def audio(recording):
    y, sr = sf.read(recording.local, dtype="float32", always_2d=True)
    if not np.isfinite(y).all() or sr < 22050:
        raise ValueError("Invalid source recording")
    x = soxr.resample(y.mean(axis=1), sr, RATE)
    # Remove subsonic handling noise. Keep all low pitched harp and drum fundamentals.
    filt = butter(
        3, 180 if recording.instrument == "Piccolo" else 24, btype="highpass", fs=RATE, output="sos"
    )
    return trim(sosfiltfilt(filt, x)).astype(np.float32)
