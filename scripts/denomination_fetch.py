"""Fetch the selected OpenScore CC0 MusicXML files. No whole-repository extraction."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path("runs/denomination")
SOURCES = {
    # Git commit, SHA256 over the ordered (path, Git blob ID) selection.
    "Lieder": (
        "38c5db510224d9facdc4b08d741fc788cfb58ea8",
        "ccffee37c420519161a49bcc11d1e9c6e21ff2a8db8466c9e2c9bd1e681c68de",
    ),
    "StringQuartets": (
        "2614b0b2958dd1ce3f52e172a43e5f4d0e29570f",
        "958120e3615816b2ba149c6e77c4c1baff799982e131e08b8c0c94364d286037",
    ),
}
EXCLUDE = {
    "abbott",
    "mahler",
    "haydn",
    "mozart",
    "beethoven",
    "schubert",
    "brahms",
    "dvořák",
    "ravel",
}


def get(url):
    for attempt in range(5):
        try:
            with urlopen(url, timeout=30) as f:
                return f.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def surname(path):
    return path.split("/")[1].split(",")[0].casefold()


def selection():
    excluded = set(EXCLUDE)
    for name, (commit, expected) in SOURCES.items():
        tree = ROOT / f"{name}.json"
        if not tree.exists():
            tree.write_bytes(
                get(f"https://api.github.com/repos/OpenScore/{name}/git/trees/{commit}?recursive=1")
            )
        rows = [
            (f["path"], f["sha"])
            for f in json.loads(tree.read_bytes())["tree"]
            if f["path"].startswith("scores/")
            and f["path"].endswith(".mxl")
            and surname(f["path"]) not in excluded
        ]
        if hashlib.sha256(json.dumps(rows).encode()).hexdigest() != expected:
            raise ValueError(f"{name} selection changed")
        for path, digest in rows:
            key = int(hashlib.sha256(surname(path).encode()).hexdigest(), 16) % 5
            split = ("fit", "fit", "fit", "cal", "test")[key] if name == "Lieder" else "transfer"
            yield split, name, path, digest
        excluded.update(surname(path) for path, _ in rows)


def destination(row):
    split, _, path, _ = row
    return ROOT / "scores" / split / Path(path).name


def fetch(row):
    _, name, path, digest = row
    dest = destination(row)
    data = (
        dest.read_bytes()
        if dest.exists()
        else get(
            f"https://raw.githubusercontent.com/OpenScore/{name}/{SOURCES[name][0]}/{quote(path)}"
        )
    )
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != digest:
        raise ValueError(f"Bad blob at {dest}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        for i, _ in enumerate(pool.map(fetch, selection()), 1):
            if i % 100 == 0:
                print(i, "scores verified", flush=True)
