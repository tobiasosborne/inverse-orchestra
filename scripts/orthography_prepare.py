"""Separate pitches, credited composers and answer keys in local OpenScore files."""

import argparse
import hashlib
import json
import resource
import subprocess
import time
import unicodedata
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import PPQ

from .denomination_fetch import EXCLUDE, ROOT, SOURCES, surname
from .duet_data import dump

PARTITIONS = ("transfer", "test", "cal", "fit")
NATURALS = (0, 2, 4, 5, 7, 9, 11)


def norm(name):
    return "".join(c for c in unicodedata.normalize("NFKD", name).casefold() if c.isalpha())


def inputs():
    """Only already installed, independently pinned scores. No fetching."""
    for collection in SOURCES:
        tree = json.loads((ROOT / (collection + ".json")).read_text())["tree"]
        lookup = {
            Path(row["path"]).name: row
            for row in tree
            if row["path"].endswith(".mxl")
            and row["path"].startswith("scores/")
            and surname(row["path"]) not in EXCLUDE
        }
        for role in ["transfer"] if collection == "StringQuartets" else ["fit", "cal", "test"]:
            for path in sorted((ROOT / "scores" / role).glob("*.mxl")):
                record = lookup[path.name]
                blob = path.read_bytes()
                if hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() != record["sha"]:
                    raise ValueError(f"Changed symbolic input {path}")
                yield role, path, norm(surname(record["path"]))


def parse_part(part, staff_index, stats):
    """Read MusicXML cursor movement. Keep the spelling at the start of a tie."""
    meter = fifths = mode = divisions = None
    sounding = {}
    notes = []
    bars = []
    for bar, measure in enumerate(part.iterfind("measure")):
        cursor = extent = onset = 0.0
        for item in measure:
            if item.tag == "attributes":
                divisions = int(item.findtext("divisions", divisions or 1))
                if item.find("transpose") is not None:
                    raise ValueError("transposition")
                for signature in item.iterfind("time"):
                    a, b = signature.findtext("beats", ""), signature.findtext("beat-type", "")
                    if not a.isdigit() or b not in ("1", "2", "4", "8", "16", "32") or cursor:
                        raise ValueError("unsupported meter")
                    meter = int(a), int(b)
                for key in item.iterfind("key"):
                    if cursor or key.find("fifths") is None:
                        raise ValueError("unsupported key")
                    fifths = int(key.findtext("fifths"))
                    if abs(fifths) > 7:
                        raise ValueError("unsupported key")
                    mode = {"major": 0, "minor": 1}.get(key.findtext("mode"), -1)
            if item.tag not in ("note", "forward", "backup"):
                continue
            if item.find("grace") is not None:
                stats["grace"] += 1
                continue
            length = int(item.findtext("duration", 0)) * PPQ / divisions
            if item.tag == "backup":
                cursor -= length
                continue
            if item.find("chord") is not None:
                cursor = onset
            onset = cursor
            cursor += length
            extent = max(extent, cursor)
            pitch = item.find("pitch")
            if pitch is None or length <= 0 or item.find("cue") is not None:
                continue
            step = "CDEFGAB".index(pitch.findtext("step"))
            accidental = float(pitch.findtext("alter", "0"))
            midi = 12 * (int(pitch.findtext("octave")) + 1) + NATURALS[step] + accidental
            if int(midi) != midi or not 0 <= midi <= 127 or abs(accidental) > 2:
                stats["unsupported_pitch"] += 1
                continue
            line = (staff_index, item.findtext("staff", "1"), item.findtext("voice", "1"))
            ties = {v.get("type") for v in item.iterfind("tie")}
            key = line, midi
            if "stop" in ties and key in sounding:
                event = sounding.pop(key)
                event[2] += length
                stats["joined"] += 1
            else:
                event = [bar, onset, length, int(midi), line, step]
                notes.append(event)
            if "start" in ties:
                sounding[key] = event
        if not meter or fifths is None:
            raise ValueError("missing initial key or meter")
        bars.append((meter, fifths, mode, round(extent)))
    return bars, notes


def read_score(filename):
    with ZipFile(filename) as archive:
        manifest = etree.fromstring(archive.read("META-INF/container.xml"))
        xml = manifest.find(".//{*}rootfile").get("full-path")
        score = etree.fromstring(archive.read(xml), parser=etree.XMLParser(resolve_entities=False))
    composer = score.findtext("identification/creator[@type='composer']")
    if not composer or any(n in composer.casefold() for n in EXCLUDE):
        raise ValueError("ineligible credit")
    stats = Counter()
    parts = [parse_part(p, j, stats) for j, p in enumerate(score.iterfind("part"))]
    grid = []
    for rows in zip(*(x[0] for x in parts), strict=True):
        if len({r[:2] for r in rows}) != 1:
            raise ValueError("inconsistent staves")
        meter, key, mode, _ = rows[0]
        width = 4 * PPQ * meter[0] // meter[1]
        extent = max(r[-1] for r in rows)
        grid.append((*meter, width, key, mode, extent))
    if len(grid) < 4:
        raise ValueError("fewer than four bars")
    meters = np.array(grid, dtype=int)
    for i in [0, -1]:
        if 0 < meters[i, 5] < meters[i, 2]:
            meters[i, 2] = meters[i, 5]
    sizes = meters[:, 2]
    edges = np.r_[0, np.cumsum(sizes)]
    staff = {}
    pitched = []
    for _, events in parts:
        for i, t, d, p, line, step in events:
            tick = edges[i] + int(np.clip(round(t), 0, sizes[i] - 1))
            end = min(edges[-1], tick + max(1, round(d)))
            stats["rounded"] += int(abs(t - round(t)) + abs(d - round(d)) > 1.0e-6)
            pitched.append((tick, end, p, staff.setdefault(line, len(staff)), step))
    if len(pitched) < 16:
        raise ValueError("fewer than sixteen notes")
    pitched = np.array(sorted(pitched), int)
    return norm(composer), meters, pitched, dict(stats)


def extract(job):
    role, path, directory, dest = job
    try:
        composer, grid, notes, report = read_score(path)
    except ValueError as exc:
        return {"role": role, "exclude": str(exc)}
    # Reject anthology directories and nonmatching directory credits.
    if directory not in composer:
        return {"role": role, "exclude": "ambiguous credit"}
    key = file_sha256(path)
    identity = hashlib.sha256(composer.encode()).hexdigest()
    skeleton = notes[:, :3].copy()
    skeleton[:, 2] -= skeleton[0, 2]
    fingerprint = hashlib.sha256(skeleton.astype("<i4").tobytes()).hexdigest()
    np.savez_compressed(dest / "inputs" / (key + ".npz"), meter=grid[:, :3], notes=notes[:, :4])
    np.savez_compressed(
        dest / "answers" / (key + ".npz"), fifths=grid[:, 3], mode=grid[:, 4], step=notes[:, 4]
    )
    return {
        "role": role,
        "key": key,
        "composer": identity,
        "fingerprint": fingerprint,
        "notes": len(notes),
        "bars": len(grid),
        "diagnostics": report,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def separate(records):
    """Reserve each credited composer for one split, prioritizing transfer."""
    seen, role = {}, {}
    for r in sorted(records, key=lambda z: PARTITIONS.index(z["role"])):
        if "exclude" in r:
            continue
        if role.setdefault(r["composer"], r["role"]) != r["role"]:
            r["exclude"] = "cross-split composer"
        elif seen.setdefault(r["fingerprint"], r) is not r:
            r["exclude"] = "duplicate transposed sequence"


def run(out, workers):
    start = time.monotonic()
    files = list(inputs())
    if len(files) != 1277:
        raise ValueError("Incomplete OpenScore installation")
    spec = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            Path("scripts/denomination_fetch.py"),
            *(ROOT / (name + ".json") for name in SOURCES),
            *(p for _, p, _ in files),
        ],
        outputs=[out / "panel.json"],
        output_dirs=[out / "inputs", out / "answers"],
        settings={
            "workers": workers,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    for name in ("inputs", "answers"):
        (out / name).mkdir()
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(extract, [(*entry, out) for entry in files]))
    separate(rows)
    dump(out / "panel.json", {"records": rows, "seconds": time.monotonic() - start})
    print(Counter(r.get("exclude", "used") for r in rows))
    for role in PARTITIONS:
        group = [r for r in rows if r["role"] == role and "exclude" not in r]
        print(
            role,
            len(group),
            len({r["composer"] for r in group}),
            sum(r["bars"] for r in group),
            sum(r["notes"] for r in group),
        )
    seal = spec.seal()
    verify_run(Path.cwd(), out, seal)
    print("Source seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    run(args.out, args.workers)
