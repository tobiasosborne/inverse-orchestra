"""Verify the paired URMP releases. Keep score and note material out of acoustic runs."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from .duet_data import dump, sha
from .fetch import download

ROOT = Path("runs/chamber")
AUDIO = ROOT / "audio"
GRADING = ROOT / "grading"
DEVELOPMENT = ROOT / "development"
CATALOGUE = Path("benchmarks/urmp.json")
DEV = {"01", "03", "05", "13", "17", "18", "26", "31", "38", "42"}
INSTRUMENTS = {
    "fl": 0,
    "ob": 1,
    "cl": 2,
    "bn": 3,
    "hn": 4,
    "tpt": 5,
    "tbn": 6,
    "vn": 8,
    "va": 9,
    "vc": 10,
    "db": 11,
    "tba": 17,
}


def catalogue():
    return json.loads(CATALOGUE.read_text())


def panels():
    rows = catalogue()["entries"]
    dev = [r for r in rows if r["id"] in DEV]
    test = [r for r in rows if r["id"] not in DEV]
    if len(dev) != 10 or len(test) != 24 or {r["id"] for r in dev} != DEV:
        raise ValueError("Incomplete panel")
    if len({r["work"] for r in test}) != 17 or {r["work"] for r in test} & {r["work"] for r in dev}:
        raise ValueError("Alternate arrangements must stay together")
    if len({r["files"][0]["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recording")
    return {"dev": dev, "test": test}


def roster(record):
    return tuple(sorted(INSTRUMENTS[k] for k in record["instruments"]))


def url(record):
    cat = catalogue()
    path = record["path"]
    if not re.fullmatch(r"[a-zA-Z0-9_]+/[a-zA-Z0-9_]+\.(?:txt|wav|mid)", path):
        raise ValueError("Unexpected filename")
    return "https://huggingface.co/datasets/{}/resolve/{}/{}".format(
        cat["repository"], cat["revision"], quote(path)
    )


def validate(path, record):
    if path.stat().st_size != record["bytes"]:
        raise ValueError("Incorrect file size")
    if "sha256" in record:
        valid = sha(path) == record["sha256"]
    else:
        raw = path.read_bytes()
        valid = (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == record["git_blob"]
        )
    if not valid:
        raise ValueError(f"Digest mismatch {path.name}")
    return path


def waveform(row, acquire=False):
    rec = row["files"][0]
    if "/AuMix_" not in rec["path"]:
        raise ValueError("Expected ensemble audio")
    path = AUDIO / (rec["sha256"] + ".wav")
    if acquire:
        download(url(rec), path)
    return validate(path, rec)


def reference_files(row, root, acquire=False):
    paths = []
    for f in row["files"][1:]:
        p = root / Path(f["path"]).name
        if acquire:
            download(url(f), p)
        paths.append(validate(p, f))
    return paths


def fetch(which):
    manifest = panels()
    with ThreadPoolExecutor(5) as pool:
        if which == "development":
            records = manifest["dev"]
            groups = list(pool.map(lambda r: reference_files(r, DEVELOPMENT, True), records))
            return sum(map(len, groups))
        records = manifest["dev"] + manifest["test"]
        files = list(pool.map(lambda r: waveform(r, True), records))
    for role, subset in manifest.items():
        # This is the entire metadata allowance exposed to the decoder.
        inputs = {r["files"][0]["sha256"]: list(roster(r)) for r in subset}
        dest = ROOT / (role + ".json")
        if not dest.exists():
            dump(dest, inputs)
        if json.loads(dest.read_text()) != inputs:
            raise ValueError("Roster changed since acquisition")
    return len(files)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("audio", "development"))
    print(fetch(p.parse_args().step), "verified files")
