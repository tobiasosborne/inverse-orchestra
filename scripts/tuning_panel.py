"""Twenty MusicNet solo piano recordings disjoint by work from the first transfer study."""

import csv
import hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from .duet_data import sha
from .external_duet import METADATA, MIRROR, SECONDS, SR, waveform
from .fetch import download
from .hammer_data import DATA, OUT
from .hammer_panel import IDS as PREVIOUS
from .hammer_panel import ROOT as PRIOR

ROOT = DATA / "confirmation"
DEST = OUT / "confirmation"
IDS = [
    2196,
    2302,
    2304,
    2248,
    2300,
    2228,
    2240,
    2215,
    2200,
    2213,
    2564,
    2390,
    2532,
    2357,
    2678,
    2575,
    2528,
    2618,
    2325,
    2556,
]


def url(identifier):
    if int(identifier) not in IDS:
        raise ValueError("Unexpected recording")
    section = "test" if str(identifier) == "2556" else "train"
    return f"{MIRROR}/{section}/{identifier}"


def panel(fetch=False):
    f = PRIOR / "catalogue.csv"
    if sha(f) != METADATA:
        raise ValueError("Changed catalogue")
    with f.open() as stream:
        rows = list(csv.DictReader(stream))
    exclude = {r["catalog_name"] for r in rows if r["id"] in PREVIOUS}
    chosen = defaultdict(dict)
    for r in sorted(
        rows, key=lambda x: hashlib.sha256(("hammer-2/" + x["id"]).encode()).hexdigest()
    ):
        if (
            r["catalog_name"] not in exclude
            and r["ensemble"] == "Solo Piano"
            and float(r["seconds"]) >= SECONDS
        ):
            group = chosen[r["composer"]]
            if len(group) < 10:
                group.setdefault(r["catalog_name"], r["id"])
    records = {
        i: {"id": i, "composer": c, "work": w} for c in sorted(chosen) for w, i in chosen[c].items()
    }
    if list(map(int, records)) != IDS:
        raise ValueError("Unexpected selection")

    def get(key):
        raw = ROOT / "raw" / (key + ".prefix")
        if fetch:
            download(url(key) + ".wav", raw, span=(0, SR * SECONDS * 4 + 65536))
        data = waveform(raw)
        digest = hashlib.sha256(data).hexdigest()
        file = ROOT / "audio" / (digest + ".wav")
        if fetch and not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(data)
        if sha(file) != digest or (PRIOR / "audio" / file.name).exists():
            raise ValueError("Changed or repeated audio")
        return digest, {**records[key], "prefix": sha(raw)}

    with ThreadPoolExecutor(5) as pool:
        result = dict(pool.map(get, records))
    if len(result) != len(IDS):
        raise ValueError("Duplicate waveform")
    return result


if __name__ == "__main__":
    print(len(panel(True)), "new recordings")
