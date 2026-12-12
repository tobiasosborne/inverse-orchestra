"""Fetch selected KRAISLER archive members and cache anonymous mixture features."""

import argparse
import hashlib
import json
import struct
import subprocess
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .fetch import download

URL = "https://zenodo.org/records/21082251/files/KRAISLER.zip?download=1"
SIZE = 1558287213
OFFSET = SIZE - 100000
DIRECTORY = "e1395cf0b7725edf162664acaec3ee55c6bbfe94fa573b848159310168e1b453"
ROOT = Path("runs/duo")
AUDIO = ROOT / "audio"
CACHE = ROOT / "features"
DEV = ROOT / "development"
GRADING = ROOT / "grading"
OUT = Path("outputs/duet/round-1")
ROOMS = ("dry", "studio", "hall")


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(f, data):
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False, default=lambda v: v.item())
        + "\n"
    )


def split(number):
    if not 1 <= number <= 20:
        raise ValueError("Invalid excerpt")
    return {1: "train", 2: "train", 3: "dev", 4: "test", 0: "test"}[number % 5]


def directory():
    depot = download(URL, ROOT / "directory.zip", span=(OFFSET, SIZE))
    if sha(depot) != DIRECTORY:
        raise ValueError("Unrecognized ZIP directory")
    with zipfile.ZipFile(depot) as z:
        return {f.filename: f for f in z.infolist()}


def member(info, dest):
    if not dest.exists():
        pos = OFFSET + info.header_offset
        tmp = dest.with_suffix(dest.suffix + ".range")
        block = download(URL, tmp, span=(pos, pos + info.compress_size + 256)).read_bytes()
        n, m = struct.unpack_from("<HH", block, 26)
        if block[:4] != b"PK\x03\x04" or block[30 : 30 + n].decode() != info.filename:
            raise ValueError("Invalid ZIP header")
        data = block[30 + n + m : 30 + n + m + info.compress_size]
        if info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        elif info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("Unsupported compression")
    else:
        data = dest.read_bytes()
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"Bad checksum {info.filename}")
    if not dest.exists():
        dest.write_bytes(data)
        tmp.unlink()
    return sha(dest)


def inputs(role):
    index = directory()
    tasks = []
    for i in range(1, 21):
        if split(i) != role:
            continue
        key = f"{i:02d}"
        for room in ROOMS:
            spec = index[f"KRAISLER/performance_wav/{key}_mix_{room}.wav"]
            tasks.append((key, room, spec))

    def get(job):
        key, room, spec = job
        path = ROOT / "mixes" / f"{key}-{room}.wav"
        h = member(spec, path)
        file = AUDIO / (h + ".wav")
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(path.read_bytes())
        return {"id": key, "room": room, "sha256": h, "crc": spec.CRC}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(get, tasks))
    dump(ROOT / (role + ".json"), rows)
    return rows


def labels(role):
    if role == "test":
        raise ValueError("Test labels can be opened only by the independent grader")
    source = directory()
    tasks = []
    for i in range(1, 21):
        if split(i) != role:
            continue
        key = f"{i:02d}"
        wanted = [
            f"performance_midi/{key}_PF.mid",
            f"annotation_csv/{key}_notes_VN.csv",
            f"annotation_csv/{key}_beats.csv",
            f"score_musicxml/{key}.musicxml",
        ]
        if role == "train":
            wanted.extend(
                f"performance_wav/{key}_{instrument}_{room}.wav"
                for room in ROOMS
                for instrument in ("PF", "VN")
            )
        for rel in wanted:
            tasks.append((source["KRAISLER/" + rel], DEV / Path(rel).name))
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(lambda v: member(*v), tasks))


def rows(role):
    result = json.loads((ROOT / (role + ".json")).read_text())
    expected = {(f"{i:02d}", room) for i in range(1, 21) if split(i) == role for room in ROOMS}
    if len(result) != len(expected) or {(r["id"], r["room"]) for r in result} != expected:
        raise ValueError("Unexpected subset")
    return result


def features(roles):
    from orchestra.listen import Listener

    start = time.monotonic()
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    listener = None
    CACHE.mkdir(parents=True, exist_ok=True)
    for role in roles:
        for i, rec in enumerate(rows(role)):
            key = rec["sha256"]
            wav = AUDIO / (key + ".wav")
            if sha(wav) != key:
                raise ValueError("Changed audio")
            path = CACHE / (key + ".npz")
            if not path.exists():
                if listener is None:
                    listener = Listener()
                tmp = path.with_suffix(".pending.npz")
                listener.extract(wav, tmp)
                tmp.replace(path)
            with np.load(path) as f:
                if str(f["sha256"]) != key:
                    raise ValueError("Cache mismatch")
            print("Acoustic features", role, i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("audio", "labels", "features"))
    parser.add_argument("roles", nargs="+", choices=("train", "dev", "test"))
    args = parser.parse_args()
    if args.step == "features":
        features(args.roles)
    else:
        for role in args.roles:
            (inputs if args.step == "audio" else labels)(role)
