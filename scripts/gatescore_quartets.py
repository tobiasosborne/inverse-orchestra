"""Matched articulation disturbances on the previously opened OpenScore quartets."""

import argparse
import hashlib
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.chamber import write_attacks
from symphony.score import Attack, Chair

from .denomination_prepare import bars
from .duet_data import dump

HOME = Path("runs/denomination")
SCORES = HOME / "scores" / "transfer"
# One archived quartet splits the cello across two staves.
PARTS = (Chair(8), Chair(8, 2), Chair(9), Chair(10), Chair(10, 2))


def source_files():
    tree = json.loads((HOME / "StringQuartets.json").read_text())["tree"]
    names = {Path(r["path"]).name: r["sha"] for r in tree if r["path"].endswith(".mxl")}
    files = sorted(SCORES.glob("*.mxl"))
    if len(files) != 57:
        raise ValueError("Expected the earlier 57 transfer scores")
    for p in files:
        data = p.read_bytes()
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if names[p.name] != digest:
            raise ValueError("Changed OpenScore transcription")
    return files


def excerpt(path):
    with ZipFile(path) as archive:
        manifest = etree.fromstring(archive.read("META-INF/container.xml"))
        xml = manifest.find(".//{*}rootfile").get("full-path")
        score = etree.fromstring(archive.read(xml), parser=etree.XMLParser(resolve_entities=False))
    composer = score.findtext("identification/creator[@type='composer']")
    parts = score.findall("part")
    if len(parts) not in (4, 5) or not composer:
        raise ValueError("Expected a credited quartet")

    def signature(rows):
        meters = {m for m, _ in rows}
        return next(iter(meters)) if len(meters) == 1 else None

    joined = zip(*map(bars, parts), strict=True)
    for meter, span in groupby(joined, signature):
        if not meter:
            continue
        take = list(islice(span, 16))
        if len(take) < 8:
            continue
        width = 4 * meter[0] / meter[1]
        notes = []
        sustained = {}
        for j, parts_in_bar in enumerate(take):
            for staff, (_, events) in enumerate(parts_in_bar):
                for a, b, voice, ties in events:
                    key = staff, voice
                    if "stop" in ties:
                        note = sustained.pop(key, None)
                        if note is None:
                            continue
                        note[1] = j * width + b
                    else:
                        note = [j * width + a, j * width + b, voice[-1], staff]
                        notes.append(note)
                    if "start" in ties:
                        sustained[key] = note
        if notes:
            return composer, meter, len(take), np.asarray(sorted(notes))
    raise ValueError("No complete passage")


def simulate(meter, count, notes, seed):
    """Use one score grid but vary local tempo, key release and articulation style."""
    rng = np.random.default_rng(seed)
    width = 4 * meter[0] / meter[1]
    edges = np.arange(count + 1) * width
    knots = np.unique(np.r_[edges, np.arange(0, edges[-1], 0.5)])
    step = rng.uniform(0.31, 0.77) * np.exp(rng.normal(0, 0.045, len(knots) - 1))
    clock = Clock(
        np.r_[0.09, 0.09 + np.cumsum(np.diff(knots) * step)], knots, edges, (meter,) * count
    )
    starts, ends, pitch, staff = notes.T
    duration = clock.time(ends) - clock.time(starts)
    length = rng.uniform(0.87, 1.04, len(notes))
    for k in range(len(PARTS)):
        for bar in range(0, count, 4):
            rows = (staff == k) & (starts >= bar * width) & (starts < (bar + 4) * width)
            if rng.random() < 0.30:
                length[rows & (duration < 0.8)] *= rng.uniform(0.43, 0.76)
    onset = clock.time(starts) + rng.normal(0, 0.013, len(notes))
    held = duration * length + rng.normal(0, 0.019, len(notes))
    # Occasional detector truncation and contamination by a later note.
    noisy = rng.random(len(notes)) < 0.12
    held[noisy] *= np.exp(rng.normal(0, 0.43, noisy.sum()))
    keep = rng.random(len(notes)) > 0.045
    for grouped in (True, False):
        attacks = tuple(
            Attack(
                max(0.0, float(onset[i])),
                max(0.0, float(onset[i])) + max(0.035, float(held[i])),
                int(pitch[i]),
                PARTS[int(staff[i])] if grouped else PARTS[0],
                76,
                1.0,
                1.0,
                int(i),
            )
            for i in np.flatnonzero(keep)
        )
        yield write_attacks(attacks, clock)[0]


def generate(job):
    path, dest = job
    composer, meter, count, notes = excerpt(path)
    group = hashlib.sha256(composer.encode()).hexdigest()
    split = "study" if int(group, 16) % 3 == 0 else "fit"
    key = file_sha256(path)
    directory = dest / key
    for variant, score in zip(
        ("assigned", "collapsed"), simulate(meter, count, notes, int(key[:16], 16)), strict=True
    ):
        score.save(directory / f"{variant}.json")
    np.save(directory / "truth.npy", notes, allow_pickle=False)
    return (
        key,
        {"composer": group, "split": split},
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def run(dest, workers):
    start = time.monotonic()
    files = source_files()
    directory = dest / "examples"
    sources = [
        *files,
        HOME / "StringQuartets.json",
        Path(__file__),
        Path("scripts/denomination_prepare.py"),
        Path("experiments/chamber/length.py"),
        Path("experiments/conductor/clock.py"),
        *(Path("symphony") / f"{s}.py" for s in ("chamber", "score", "quantize", "placement")),
    ]
    outputs = [
        directory / file_sha256(p) / name
        for p in files
        for name in ("assigned.json", "collapsed.json", "truth.npy")
    ]
    lock = begin_run(
        Path.cwd(),
        dest,
        inputs=sources,
        outputs=[*outputs, dest / "split.json", dest / "resources.json"],
        output_dirs=[directory],
        settings={"git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()},
    )
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(generate, [(p, directory) for p in files]))
    dump(dest / "split.json", {k: r for k, r, _ in rows})
    dump(
        dest / "resources.json",
        {"seconds": time.monotonic() - start, "peak_worker_kib": max(m for _, _, m in rows)},
    )
    seal = lock.seal()
    verify_run(Path.cwd(), dest, seal)
    print("Simulation seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = p.parse_args()
    run(args.out, args.workers)
