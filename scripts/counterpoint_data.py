"""Audio-only inventory and acoustic passes for the remaining QuartSet excerpts."""

import csv
import hashlib
import json
import shutil
import subprocess
import time
import zipfile
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.provenance.cache import AudioCache, CacheKey

from .fetch import download
from .quartet_data import CACHE, CAT_HASH, CATALOGUE, archive, digest, dump, group, items

BASE = Path("runs/counterpoint")
AUDIO = BASE / "audio"
FEATURES = BASE / "observations"
RECEIPT = BASE / "observations.json"
PANEL_HASH = "bfaabe088fcf60a924b28c101aaa819d4c2c66d2d77c4fd2b57bda846db8eadc"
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
    if PANEL.exists():
        if digest(PANEL) != PANEL_HASH or json.loads(PANEL.read_text()) != panel:
            raise ValueError("Changed membership or metadata")
    else:
        dump(PANEL, panel)
    if digest(PANEL) != PANEL_HASH:
        raise ValueError("Panel differs from the original audio inventory")
    return panel


def padding(d):
    """Match the historical Linked view of a truncated entrance."""
    strong = d["meta"][d["repair"] > 0, 0]
    if not len(strong):
        return False
    first = float(strong.min())
    return first >= 0.25 and d["env"][: round(first * 50)].mean() >= 0.1 * np.median(d["env"])


def cache():
    checklist = Path("scripts/models.sha256")
    weights = [s.split(maxsplit=1)[1] for s in checklist.read_text().splitlines() if s]
    return AudioCache(
        Path.cwd(),
        FEATURES,
        source=[Path(__file__), "orchestra/listen.py", checklist],
        weights=weights,
        schema="counterpoint/2",
        settings={k: version(k) for k in ("torch", "soxr", "soundfile", "dettato", "beat-this")},
    )


def unpack(result, identity):
    if str(result["sha256"]) != identity:
        raise ValueError("Wrong audio")
    main = {k: v for k, v in result.items() if not k.startswith("edge_")}
    edge = {k[5:]: v for k, v in result.items() if k.startswith("edge_")}
    if bool(edge) != bool(padding(main)):
        raise ValueError("Unexpected edge pass")
    return main, edge or None


def load(bank, identity):
    arrays = bank.load(CacheKey(identity, bank.bundle_sha256))
    if arrays is None:
        raise ValueError(f"Missing evidence for {identity}")
    return unpack(arrays, identity)


def calculate(model, wav):
    with TemporaryDirectory() as work:
        tmp = Path(work) / "notes.npz"
        model.extract(wav, tmp)
        with np.load(tmp) as z:
            main = dict(z)
    if padding(main):
        import soundfile as sf
        import soxr
        from dettato.grouper import retune

        x, rate = sf.read(wav, dtype="float32", always_2d=True)
        signal = np.pad(soxr.resample(x.mean(1), rate, 16000), (16000, 16000))
        extra = model.pitched(signal, retune.ratio(signal))
        extra["meta"][:, :2] -= 1
        main.update({"edge_" + k: v for k, v in extra.items()})
    return main


def extract(model, wav, bank):
    key = bank.key(wav)
    if key.audio_sha256 != wav.stem:
        raise ValueError("Wrong audio")
    result = bank.load(key)
    if result is None:
        # Both views must hear the same immutable snapshot, even during a
        # concurrent replacement of the original file.
        with TemporaryDirectory() as work:
            alias = Path(work) / "mixture.wav"
            shutil.copyfile(wav, alias)
            if digest(alias) != key.audio_sha256:
                raise ValueError("Input changed")
            result = calculate(model, alias)
        if bank.key(wav) != key:
            raise ValueError("Input changed")
        unpack(result, key.audio_sha256)
        bank.store(key, result)
    unpack(result, key.audio_sha256)
    return digest(bank.path(key))


def main():
    from orchestra.listen import Listener

    if OUT.exists() or REFERENCES.exists():
        raise FileExistsError("Preserve earlier predictions")
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    panel = prepare()
    bank = cache()
    hashes = sorted({r["sha256"] for r in panel})
    model = Listener()
    inputs = {}
    start = time.monotonic()
    for n, key in enumerate(hashes, 1):
        inputs[key] = extract(model, AUDIO / (key + ".wav"), bank)
        print("Completed", n, len(hashes), round(time.monotonic() - start, 1), flush=True)
    receipt = {"panel": digest(PANEL), "inputs": inputs, "bundle": bank.bundle_sha256}
    if RECEIPT.exists() and json.loads(RECEIPT.read_text()) != receipt:
        raise ValueError("New evidence must have its own run")
    if not RECEIPT.exists():
        dump(RECEIPT, receipt)


if __name__ == "__main__":
    main()
