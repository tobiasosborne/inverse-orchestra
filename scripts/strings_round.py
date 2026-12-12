"""Freeze before testing. Fetch only nominated ZIP members in separate stages."""

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

BASE = Path("outputs/strings")
CACHE = Path("runs/strings")
FREEZE = BASE / "frozen"
MODES = ["audio", "roster"]
SELECTION = Path(__file__).resolve().parents[1] / "benchmarks/quartset.json"
SPEC = json.loads(SELECTION.read_text())
URL = "https://zenodo.org/api/records/15708701/files/QuartSet.zip/content"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def put(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def inputs(item):
    return BASE / item["input"].get("path", "transfer/input.wav")


def get_range(file, start, n):
    if file.exists() and file.stat().st_size == n:
        return file.read_bytes()
    file.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--max-time",
            "180",
            "--retry",
            "2",
            "--range",
            f"{start}-{start + n - 1}",
            URL,
            "-o",
            str(file),
        ],
        check=True,
    )
    data = file.read_bytes()
    if len(data) != n:
        raise OSError("Server did not return the requested range")
    return data


def fetch(entry, path):
    if not path.exists():
        folder = CACHE / "ranges"
        offset = SPEC["archive_bytes"] - 400000
        directory = folder / "directory.zip"
        get_range(directory, offset, 400000)
        with zipfile.ZipFile(directory) as z:
            info = z.getinfo(entry["member"])
        raw = get_range(
            folder / (path.parent.name + "-" + path.name + ".range"),
            offset + info.header_offset,
            info.compress_size + 256,
        )
        if raw[:4] != b"PK\x03\x04":
            raise ValueError("Invalid archive header")
        n, m = struct.unpack_from("<HH", raw, 26)
        if raw[30 : 30 + n].decode() != info.filename:
            raise ValueError("Unexpected ZIP member")
        buf = zlib.decompress(raw[30 + n + m : 30 + n + m + info.compress_size], -15)
    else:
        buf = path.read_bytes()
    if len(buf) != entry["bytes"] or zlib.crc32(buf) != int(entry["crc32"], 16):
        raise ValueError(f"Bad checksum {entry['member']}")
    if "sha256" in entry and hashlib.sha256(buf).hexdigest() != entry["sha256"]:
        raise ValueError("Unexpected waveform")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf)
    print(path, sha(path), flush=True)


def freeze():
    if FREEZE.exists():
        raise FileExistsError(
            "Keep the previous freeze. Use a separate directory for later experiments."
        )
    if (BASE / "grading").exists():
        raise ValueError("Test references are already present")
    files = []
    for name in ["strings", "orchestra", "edition"]:
        for p in Path(name).glob("*.py"):
            if p.name in ("grade.py", "train.py", "corpus.py"):
                continue
            files.append(p)
    files.extend(
        [Path("requirements.txt"), Path("scripts/models.sha256"), Path("scripts/strings_round.py")]
    )
    for p in files:
        dest = FREEZE / "source" / p
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    put(
        FREEZE / "freeze.json",
        {
            "source": {str(p): sha(p) for p in files},
            "selection": sha(SELECTION),
            "players": ["Cello", "Violin", "Viola", "Violin"],
            "modes": MODES,
        },
    )
    print("Frozen", sha(FREEZE / "freeze.json"))


def verify():
    spec = json.loads((FREEZE / "freeze.json").read_text())
    for name, h in spec["source"].items():
        if sha(FREEZE / "source" / name) != h:
            raise ValueError(f"Modified file {name}")
    if spec["selection"] != sha(SELECTION):
        raise ValueError("Changed benchmark")
    return spec


def batch():
    spec = verify()
    if (BASE / "grading").exists():
        raise ValueError("First-pass references already released")
    subprocess.run(["sha256sum", "-c", "scripts/models.sha256"], check=True)
    cache = CACHE / "acoustic"
    for item in SPEC["clips"]:
        wav = inputs(item)
        fetch(item["input"], wav)
        for mode in spec["modes"]:
            dest = FREEZE / item["role"] / mode
            record = dest / "run.json"
            if record.exists():
                continue
            dest.mkdir(parents=True, exist_ok=True)
            args = [
                sys.executable,
                "-m",
                "strings.transcribe",
                str(wav.resolve()),
                "-o",
                str(dest.resolve()),
                "--cache",
                str(cache.resolve()),
            ]
            if mode == "roster":
                args += ["--players", *spec["players"]]
            source = FREEZE / "source"
            weights = source / "weights"
            if not weights.exists():
                weights.symlink_to(Path("weights").resolve(), target_is_directory=True)
            import os

            env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1")
            with (dest / "run.log").open("w") as log:
                proc = subprocess.run(
                    args, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
                )
            xml = dest / "Concert-score.musicxml"
            out = {
                "input": sha(wav),
                "freeze": sha(FREEZE / "freeze.json"),
                "status": proc.returncode,
                "xml": sha(xml) if xml.exists() else None,
            }
            put(record, out)
            print(item["role"], mode, out, flush=True)
    (FREEZE / "source" / "weights").unlink(missing_ok=True)
    put(
        FREEZE / "predictions.json",
        {
            f"{item['role']}/{mode}": sha(FREEZE / item["role"] / mode / "run.json")
            for item in SPEC["clips"]
            for mode in MODES
        },
    )


def references():
    verify()
    records = json.loads((FREEZE / "predictions.json").read_text())
    for item in SPEC["clips"]:
        for mode in MODES:
            key = f"{item['role']}/{mode}"
            record = FREEZE / key / "run.json"
            if sha(record) != records[key]:
                raise ValueError("Modified run manifest")
            row = json.loads(record.read_text())
            if row["freeze"] != sha(FREEZE / "freeze.json") or row["input"] != sha(inputs(item)):
                raise ValueError("Mismatch in freeze or input")
            if not row["xml"] or row["xml"] != sha(record.parent / "Concert-score.musicxml"):
                raise ValueError(f"Missing or modified prediction {key}")
    for item in SPEC["clips"]:
        fetch(item["reference"], BASE / "grading" / (item["id"] + ".krn"))


if __name__ == "__main__":
    steps = {"freeze": freeze, "predict": batch, "references": references}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=steps)
    steps[parser.parse_args().stage]()
