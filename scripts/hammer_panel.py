"""Form a balanced solo piano panel from the pinned MusicNet catalogue, audio only."""

import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .duet_data import sha
from .external_duet import CATALOGUE, METADATA, MIRROR, SECONDS, SR, waveform
from .fetch import download
from .hammer_data import DATA, OUT

ROOT = DATA / "musicnet"
DEST = OUT / "musicnet"
IDS = [
    "2212",
    "2210",
    "2224",
    "2229",
    "2231",
    "2307",
    "2310",
    "2237",
    "2538",
    "2593",
    "2477",
    "2512",
    "2371",
    "2590",
    "2424",
    "2567",
    "1773",
    "1777",
    "1764",
    "1751",
    "1734",
    "1768",
    "1755",
    "1757",
]


def url(key):
    if key not in IDS:
        raise ValueError("Unexpected panel member")
    return f"{MIRROR}/train/{key}"


def select(rows):
    selected = defaultdict(dict)
    for r in sorted(
        rows, key=lambda x: hashlib.sha256(("hammer-1/" + x["id"]).encode()).hexdigest()
    ):
        if r["ensemble"] == "Solo Piano" and float(r["seconds"]) >= SECONDS:
            group = selected[r["composer"]]
            if len(group) < 8:
                group.setdefault(r["catalog_name"], r["id"])
    return {
        key: {"composer": name, "work": work}
        for name in sorted(selected)
        for work, key in selected[name].items()
    }


def panel(fetch=False):
    meta = ROOT / "catalogue.csv"
    if fetch:
        download(CATALOGUE, meta)
    if sha(meta) != METADATA:
        raise ValueError("Different catalogue")
    with meta.open() as f:
        choices = select(csv.DictReader(f))
    if list(choices) != IDS:
        raise ValueError("Panel selection changed")

    def prepare(key):
        raw = ROOT / "raw" / (key + ".prefix")
        if fetch:
            download(url(key) + ".wav", raw, span=(0, SR * SECONDS * 4 + 65536))
        data = waveform(raw)
        digest = hashlib.sha256(data).hexdigest()
        file = ROOT / "audio" / (digest + ".wav")
        if fetch and not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        if sha(file) != digest:
            raise ValueError("Changed audio")
        return digest, {"id": key, "prefix": sha(raw), **choices[key]}

    with ThreadPoolExecutor(5) as pool:
        result = dict(pool.map(prepare, choices))
    if len(result) != len(IDS):
        raise ValueError("Repeated audio")
    return result


if __name__ == "__main__":
    print(len(panel(True)), "solo recordings")
