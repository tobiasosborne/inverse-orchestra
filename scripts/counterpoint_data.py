"""Audio-only inventory and acoustic passes for the remaining QuartSet excerpts."""

import csv
import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

from .quartet_data import CACHE, CAT_HASH, CATALOGUE, archive, digest, download, dump, group, items

BASE = Path("runs/counterpoint")
AUDIO = BASE / "audio"
FEATURES = BASE / "features"
PANEL = BASE / "panel.json"
OUT = Path("outputs/counterpoint")
REFERENCES = BASE / "grading"


def remaining(rows, used):
    """Check that the two panels partition the catalogue exactly."""
    selected = []
    seen = set()
    for r in rows:
        key = r["ID"]
        if key in seen:
            raise ValueError("Duplicate catalogue row")
        seen.add(key)
        special = r["Chords"] != "No" or r["Clef Change"] != "No"
        if special == (key in used):
            raise ValueError("Unexpected overlap or missing excerpt")
        if special:
            selected.append({"id": key, "work": group(r)})
    if not used.issubset(seen):
        raise ValueError("Unknown old excerpt")
    return selected


def prepare():
    if PANEL.exists():
        return json.loads(PANEL.read_text())
    path = download(CATALOGUE, CACHE / "catalogue.csv")
    if digest(path) != CAT_HASH:
        raise ValueError("Changed catalogue")
    old = {r["id"]: r["sha256"] for section in ("train", "dev", "test") for r in items(section)}
    with path.open(encoding="utf-8-sig") as f:
        panel = remaining(csv.DictReader(f), set(old))
    AUDIO.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(archive()) as z:
        for r in panel:
            raw = z.read(f"wav/{r['id']}.wav")
            h = hashlib.sha256(raw).hexdigest()
            if h in old.values():
                raise ValueError("Audio reused across panels")
            dest = AUDIO / (h + ".wav")
            if not dest.exists():
                dest.write_bytes(raw)
            if digest(dest) != h:
                raise ValueError("Changed audio")
            r["sha256"] = h
    counts = (len(panel), len({r["sha256"] for r in panel}), len({r["work"] for r in panel}))
    if counts != (246, 234, 20):
        raise ValueError(counts)
    dump(PANEL, panel)
    return panel


def padding(d):
    """Match the historical Linked view of a truncated entrance."""
    strong = d["meta"][d["repair"] > 0, 0]
    if not len(strong):
        return False
    first = float(strong.min())
    return first >= 0.25 and d["env"][: round(first * 50)].mean() >= 0.1 * np.median(d["env"])


def extract(model, wav):
    key = wav.stem
    if digest(wav) != key:
        raise ValueError("Wrong audio")
    file = FEATURES / (key + ".npz")
    if not file.exists():
        tmp = file.with_suffix(".pending.npz")
        model.extract(wav, tmp)
        tmp.replace(file)
    with np.load(file) as data:
        if str(data["sha256"]) != key:
            raise ValueError("Wrong features")
        edge = padding(data)
    other = FEATURES / (key + "-edge.npz")
    if edge and not other.exists():
        import soundfile as sf
        import soxr
        from dettato.grouper import retune

        x, rate = sf.read(wav, dtype="float32", always_2d=True)
        signal = np.pad(soxr.resample(x.mean(1), rate, 16000), (16000, 16000))
        extra = model.pitched(signal, retune.ratio(signal))
        extra["meta"][:, :2] -= 1
        tmp = other.with_suffix(".pending.npz")
        np.savez_compressed(tmp, **extra, sha256=key)
        tmp.replace(other)
    if other.exists() != bool(edge):
        raise ValueError("Unrequested edge pass")
    return {"main": digest(file), "edge": digest(other) if edge else None}


def main():
    from orchestra.listen import Listener

    if OUT.exists() or REFERENCES.exists():
        raise FileExistsError("Preserve earlier predictions")
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    panel = prepare()
    print("Audio panel", digest(PANEL), flush=True)
    hashes = sorted({r["sha256"] for r in panel})
    FEATURES.mkdir(exist_ok=True, parents=True)
    model = Listener()
    inputs = {}
    start = time.monotonic()
    for n, key in enumerate(hashes, 1):
        inputs[key] = extract(model, AUDIO / (key + ".wav"))
        print("Completed", n, len(hashes), round(time.monotonic() - start, 1), flush=True)
    dump(
        BASE / "features.json",
        {
            "panel": digest(PANEL),
            "inputs": inputs,
            "source": digest(Path(__file__)),
            "listener": digest(Path("orchestra/listen.py")),
            "models": digest(Path("scripts/models.sha256")),
        },
    )


if __name__ == "__main__":
    main()
