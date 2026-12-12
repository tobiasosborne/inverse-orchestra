"""Work-disjoint splits, anonymous WAVs and reference-free acoustic caching."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

from .fetch import download

CACHE = Path("runs/clock")
OUT = Path("outputs/clock/round-1")
PANEL = CACHE / "split.json"
AUDIO = CACHE / "audio"
FEATURES = CACHE / "features"
TRAINING = CACHE / "development"
GRADING = CACHE / "grading"
CATALOGUE = "https://raw.githubusercontent.com/erumbold/QuartSet/main/quartset-metadata.csv"
CAT_HASH = "ed216d53e940793ed6a70d8b10f448a01edf14f51cf70652a7419f1071f0cf9d"
ARCHIVE = "https://zenodo.org/records/15708701/files/QuartSet.zip?download=1"
MD5 = "ba8e1b46c837dfa63d4c33db5cb3fe8a"
DEV = {"Mozart K421", "Dvorak OP96", "Beethoven OP132"}
ROSTER = ("Cello", "Violin", "Viola", "Violin")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    data = (
        json.dumps(obj, sort_keys=True, allow_nan=False, indent=2, default=lambda v: v.item())
        + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data)


def archive():
    return download(ARCHIVE, CACHE / "QuartSet.zip", digest=MD5)


def group(row):
    return row["Composer"] + " " + row["Catalog No."]


def split(rows, seen):
    known = {group(r) for r in rows if r["ID"] in seen}
    if not DEV <= known:
        raise ValueError("Missing validation works")
    result = {"train": [], "dev": [], "test": []}
    for r in rows:
        if r["Chords"] != "No" or r["Clef Change"] != "No":
            continue
        work = group(r)
        role = "dev" if work in DEV else "train" if work in known else "test"
        result[role].append({"id": r["ID"], "work": work})
    return result


def prepare():
    if PANEL.exists():
        raise FileExistsError(PANEL)
    cat = download(CATALOGUE, CACHE / "catalogue.csv")
    if digest(cat) != CAT_HASH:
        raise ValueError("Catalogue changed")
    with cat.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    seen = {r["id"] for r in json.loads(Path("benchmarks/quartset.json").read_text())["clips"]}
    panel = json.loads(Path("benchmarks/adaptation.json").read_text())
    seen.update(Path(r["test"]["member"]).stem for r in panel["items"])
    result = split(rows, seen)
    if [len(result[k]) for k in ("train", "dev", "test")] != [193, 39, 82]:
        raise ValueError("Unexpected split")
    AUDIO.mkdir(exist_ok=True, parents=True)
    TRAINING.mkdir(exist_ok=True, parents=True)
    hashes = {}
    with zipfile.ZipFile(archive()) as z:
        for role, records in result.items():
            for record in records:
                key = record["id"]
                wav = z.read(f"wav/{key}.wav")
                code = hashlib.sha256(wav).hexdigest()
                if code in hashes and hashes[code] != role:
                    raise ValueError("Cross-split duplicate")
                hashes[code] = role
                record["sha256"] = code
                (AUDIO / (code + ".wav")).write_bytes(wav)
                if role != "test":
                    reference = TRAINING / f"{key}.krn"
                    reference.write_bytes(z.read(f"krn/{key}.krn"))
                    record["reference"] = digest(reference)
            print(role, len(records), len({r["work"] for r in records}), flush=True)
    dump(PANEL, result)
    print("Split SHA-256", digest(PANEL))


def items(role):
    return json.loads(PANEL.read_text())[role]


def audio(record):
    path = AUDIO / (record["sha256"] + ".wav")
    if digest(path) != record["sha256"]:
        raise ValueError("Changed audio")
    return path


def features(roles):
    from orchestra.listen import Listener

    start = time.monotonic()
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    model = None
    FEATURES.mkdir(exist_ok=True, parents=True)
    for role in roles:
        for i, rec in enumerate(items(role)):
            path = audio(rec)
            key = rec["sha256"]
            dest = FEATURES / (key + ".npz")
            for folder in (Path("runs/adaptation/acoustic"), Path("runs/strings/acoustic")):
                if not dest.exists() and (folder / dest.name).exists():
                    shutil.copyfile(folder / dest.name, dest)
            if not dest.exists():
                if model is None:
                    model = Listener()
                tmp = dest.with_suffix(".pending.npz")
                model.extract(path, tmp)
                tmp.replace(dest)
            with np.load(dest) as d:
                if str(d["sha256"]) != key:
                    raise ValueError("Acoustic cache mismatch")
            print("Extracted", role, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "development", "test"))
    step = parser.parse_args().step
    if step == "prepare":
        prepare()
    else:
        features(["test"] if step == "test" else ["dev", "train"])
