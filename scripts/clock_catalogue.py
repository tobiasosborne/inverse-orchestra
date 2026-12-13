"""Reproduce the selection from public MusicNet file metadata without opening assets."""

import csv
import hashlib
import io
import json
from pathlib import Path

from .live_catalogue import _get_metadata

STUDY = Path("benchmarks/clock-transfer-sources.json")
CATALOGUE = "https://zenodo.org/api/records/5120004/files/musicnet_metadata.csv/content"
SHA = "1308d938bafb594e3b0471f2bdda3630da352f881857f265f92114cf398de7ca"
MIRROR = "DreamyWanderer/MusicNet"
PIN = "15078b3037afe83bdcacb9cea14232e4debffd2b"
GROUPS = (
    "Wind Octet",
    "Clarinet Quintet",
    "Pairs Clarinet-Horn-Bassoon",
    "Wind and Strings Octet",
    "String Sextet",
    "Viola Quintet",
)


def get():
    raw = _get_metadata(CATALOGUE)
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Different metadata release")
    listings = {}
    for split in ("train", "test"):
        url = f"https://huggingface.co/api/datasets/{MIRROR}/tree/{PIN}/data/{split}?recursive=false&expand=false"
        entries = json.loads(_get_metadata(url))
        for item in entries:
            name = Path(item["path"]).name
            if name in listings:
                raise ValueError("Ambiguous archive filename")
            listings[name] = item
    rows = []
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if r["ensemble"] not in GROUPS:
            continue
        key = r["id"]
        a, b = listings[key + ".wav"], listings[key + ".csv"]
        rows.append(
            {
                "id": key,
                "work": r["composer"] + " " + r["catalog_name"],
                "movement": r["movement"],
                "ensemble": r["ensemble"],
                "performer_credit": r["source"],
                "alignment_credit": r["transcriber"],
                "seconds": int(r["seconds"]),
                "audio": {"path": a["path"], "bytes": a["size"], "sha256": a["lfs"]["oid"]},
                "labels": {"path": b["path"], "bytes": b["size"], "git_blob": b["oid"]},
            }
        )
    if (
        len(rows) != 21
        or len({r["work"] for r in rows}) != 8
        or len({r["audio"]["sha256"] for r in rows}) != 21
    ):
        raise ValueError("Unexpected catalogue coverage")
    return {
        "catalogue": CATALOGUE,
        "sha256": SHA,
        "mirror": {"repository": MIRROR, "revision": PIN},
        "recordings": rows,
    }


if __name__ == "__main__":
    data = get()
    if STUDY.exists():
        if json.loads(STUDY.read_text()) != data:
            raise ValueError("Changed catalogue")
    else:
        with STUDY.open("x") as f:
            json.dump(data, f, sort_keys=True, indent=2)
            f.write("\n")
    print(
        "Selected",
        len(data["recordings"]),
        "recordings",
        sum(v["seconds"] for v in data["recordings"]),
        "seconds",
    )
