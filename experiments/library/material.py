"""Acquisition and provenance. Never import these routines from the renderer."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from .analysis import OMIT, RATE, analyze, audit, condition, dynamic, pitch_labels, scales
from .features import Observations

MANIFEST = Path("benchmarks/library-sources.json")
ROOT = Path("runs/library")
IOWA = "https://theremin.music.uiowa.edu/sound%20files/MIS/"
TINYSOL = "https://zenodo.org/records/3685367/files/"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def download(root, filename, url, sha256):
    path = root / filename
    root.mkdir(exist_ok=True, parents=True)
    if path.is_file():
        if digest(path) != sha256:
            raise ValueError(f"Unexpected checksum for {path}")
        return path
    tmp = path.with_suffix(path.suffix + ".tmp")
    subprocess.run(["curl", "-fsSL", "--retry", "4", "-C", "-", url, "-o", tmp], check=True)
    if digest(tmp) != sha256:
        raise ValueError(f"Unexpected download checksum for {path}")
    tmp.replace(path)
    return path


def sources(role):
    return [r for r in json.loads(MANIFEST.read_text())["iowa"] if r["role"] == role]


def iowa_path(row):
    return download(ROOT / "sources", Path(row["url"]).name, IOWA + row["url"], row["sha256"])


def tinysol():
    for filename, sha in json.loads(MANIFEST.read_text())["tinysol"].items():
        download(ROOT / "external", filename, TINYSOL + filename + "?download=1", sha)
    return ROOT / "external"


def measure_iowa(path, pluck=False):
    """Summarize the chromatic scales and retain an audit trail of every candidate."""
    rows, records = [], []
    for name, audio in scales(path):
        x = condition(audio, name)
        spans, pitch, measured = audit(x, name, pluck)
        start, end = pitch_labels(name)
        for i, ((a, b), q, obs) in enumerate(zip(spans, pitch, measured, strict=True)):
            record = {
                "file": name,
                "index": i,
                "pitch": int(q),
                "measured_midi": round(float(obs), 3),
                "span": [int(start), int(end)],
                "start_s": float(a / RATE),
                "end_s": float(b / RATE),
            }
            records.append(record)
            if i in OMIT.get(name, set()):
                record["exclude"] = "duplicate"
                continue
            m = analyze(x[a:b], q, pluck)
            rows.append((q, dynamic(name), m.shape, m.noise, m.controls))
            record["row"] = len(rows) - 1
    if not rows:
        raise ValueError(f"No usable notes in {path}")
    return Observations(*(np.array(row) for row in zip(*rows, strict=True))), records
