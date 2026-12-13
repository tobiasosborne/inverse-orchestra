"""Verify live-chamber selection using catalogue and object metadata only."""

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from urllib.request import urlopen

from .live_acquire import inventory

CATALOGUE_LIMIT = 1024 * 1024


def _get_metadata(url):
    with urlopen(url, timeout=30) as f:
        raw = f.read(CATALOGUE_LIMIT + 1)
    if len(raw) > CATALOGUE_LIMIT:
        raise ValueError("Metadata response exceeded its bound")
    return raw


def verify_catalogue(repo=None):
    panel = inventory(repo)
    release = panel["musicnet"]
    raw = _get_metadata(release["catalogue_url"])
    if hashlib.sha256(raw).hexdigest() != release["catalogue_sha256"]:
        raise ValueError("Changed MusicNet track catalogue")
    selection = {}
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        if r["composer"] == "Cambini" and r["ensemble"] == "Wind Quintet":
            work = re.fullmatch(r"JOHN([1-3])", r["catalog_name"])
            movement = re.match(r"\s*(\d+)\b", r["movement"])
            if not work or not movement:
                raise ValueError("Changed work or movement in the track catalogue")
            if (
                r["source"] != release["performance_credit"]
                or r["transcriber"] != release["score_midi_credit"]
            ):
                raise ValueError("Changed MusicNet attribution")
            selection[r["id"]] = (f"cambini-quintet-{work[1]}", int(movement[1]), int(r["seconds"]))
    pinned = {
        r["id"]: (r["work"], r["movement"], r["catalogue_seconds"]) for r in panel["recordings"]
    }
    if selection != pinned:
        raise ValueError("Catalogue predicate does not reproduce the pinned panel")

    where = panel["mirror"]
    tree = f"https://huggingface.co/api/datasets/{where['repository']}/tree/{where['revision']}/data/train"
    listing = {
        p["path"]: p for p in json.loads(_get_metadata(tree + "?recursive=false&expand=false"))
    }
    for row in panel["recordings"]:
        audio, labels = row["audio"], row["labels"]
        a, t = listing[audio["path"]], listing[labels["path"]]
        if (a["lfs"]["oid"], a["size"]) != (audio["sha256"], audio["bytes"]):
            raise ValueError("Changed mirror waveform object metadata")
        if (t["oid"], t["size"]) != (labels["git_blob"], labels["bytes"]):
            raise ValueError("Changed mirror alignment object metadata")
    record = json.loads(_get_metadata("https://zenodo.org/api/records/5120004"))
    remote = next(f for f in record["files"] if f["key"] == "musicnet_midis.tar.gz")
    archive = panel["reference_midi_archive"]
    if (remote["checksum"], remote["size"]) != (f"md5:{archive['md5']}", archive["bytes"]):
        raise ValueError("Changed score archive metadata")
    return {
        "movements": len(selection),
        "works": len({r[0] for r in selection.values()}),
        "catalogue_seconds": sum(r[2] for r in selection.values()),
        "waveform_object_bytes": sum(r["audio"]["bytes"] for r in panel["recordings"]),
        "score_archive_bytes": archive["bytes"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(verify_catalogue(args.repo), indent=2))


if __name__ == "__main__":
    main()
