"""Generate anonymous clock proposals on already graded development material."""

import argparse
import json
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.conductor.reader import pool
from experiments.metre.score import _entrance
from experiments.quartet.clock import attacks
from orchestra.corpus import material
from orchestra.evidence import events

from . import duet_data as duet
from . import quartet_data as quartet
from .duet_data import dump, sha

ROOT = Path("runs/conductor")
WEIGHTS = Path("weights/sections.npz")


def panel():
    """Roles and identities are available to the study harness only."""
    for role in ("dev", "test"):
        for r in duet.rows(role):
            yield dict(r, work=r["id"], role=role, corpus="duet")
    for role in ("train", "dev", "test"):
        for f in material(role):
            with np.load(f) as d:
                key = str(d["sha256"])
            yield {
                "id": f.stem,
                "sha256": key,
                "work": f.stem.split("_")[3].split("-")[0],
                "role": role,
                "corpus": "bsed",
            }
        for r in quartet.items(role):
            yield dict(r, role=role, corpus="quartet")


def paths(r):
    key = r["sha256"]
    role, corpus = r["role"], r["corpus"]
    if corpus == "bsed":
        return Path("runs/bsed") / (r["id"] + ".npz"), WEIGHTS
    out = duet.OUT if corpus == "duet" else quartet.OUT
    out = out if role == "test" else out.parent / "development"
    if corpus == "duet":
        return duet.CACHE / (key + ".npz"), out / "predictions" / (key + ".npz")
    return quartet.FEATURES / (key + ".npz"), None


def verify(r):
    key = r["sha256"]
    feature, event = paths(r)
    digests = {str(f): sha(f) for f in (feature, event) if f}
    if r["corpus"] == "bsed" or r["role"] == "train":
        return digests
    out = duet.OUT if r["corpus"] == "duet" else quartet.OUT
    if r["role"] != "test":
        out = out.parent / "development"
    seal = json.loads((out / "seal.json").read_text())
    freeze = json.loads((out / "freeze.json").read_text())
    if seal["freeze"] != sha(out / "freeze.json"):
        raise ValueError("Original freeze changed")
    if event:
        expected = freeze["features"][key]["features"]
        if digests[str(event)] != seal["files"][key]:
            raise ValueError("Original attacks changed")
    else:
        expected = freeze["features"][feature.name]
    if digests[str(feature)] != expected:
        raise ValueError("Original acoustic cache changed")
    return digests


def audio(r):
    feature, event = paths(r)
    with np.load(feature) as d:
        if str(d["sha256"]) != r["sha256"]:
            raise ValueError("Incorrect feature file")
        if r["corpus"] == "duet":
            with np.load(event) as f:
                notes = _entrance(d["base"], f["fusion"])
        elif r["corpus"] == "quartet":
            idx = attacks(d)
            notes = np.column_stack((d["meta"][idx, :3], np.zeros(len(idx))))
        else:
            with np.load(event) as weights:
                chosen = events(dict(d), dict(weights))
            notes = np.asarray([(n.start, n.end, n.pitch, n.part) for n in chosen])
        return {"beat": d["beat"], "env": d["env"]}, notes


def save(job):
    dest, r = job
    start = time.monotonic()
    inputs = verify(r)
    d, notes = audio(r)
    bank, names, x, prior = pool(d, notes)
    key = r["sha256"]
    path = dest / (key + ".npz")
    np.savez_compressed(
        path,
        features=names,
        x=x,
        prior=prior,
        notes=notes,
        clocks=json.dumps([c.as_dict() for c in bank], allow_nan=False, default=lambda v: v.item()),
    )
    return {
        "file": sha(path),
        "inputs": inputs,
        "count": len(bank),
        "seconds": time.monotonic() - start,
        "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def read(dest, key):
    path = dest / (key + ".npz")
    with np.load(path, allow_pickle=False) as data:
        bank = [Clock.from_dict(c) for c in json.loads(str(data["clocks"]))]
        return bank, tuple(data["features"]), data["x"], data["prior"], data["notes"]


def source():
    return {
        str(path): sha(path)
        for path in [
            Path(__file__).relative_to(Path.cwd()),
            *sorted(Path("experiments/conductor").glob("*.py")),
            Path("experiments/metre/pulse.py"),
            Path("experiments/metre/score.py"),
            Path("experiments/quartet/clock.py"),
            Path("orchestra/evidence.py"),
        ]
    }


def check(dest):
    state = json.loads((dest / "manifest.json").read_text())
    if state["source"] != source() or state["panel"] != list(panel()):
        raise ValueError("Changed source or split")
    for key, record in state["files"].items():
        if sha(dest / (key + ".npz")) != record["file"]:
            raise ValueError("Changed candidate pool")
    return state


def build(dest, workers):
    start = time.monotonic()
    dest.mkdir(parents=True, exist_ok=False)
    data = list(panel())
    unique = {}
    for r in data:
        previous = unique.setdefault(r["sha256"], r)
        if previous["role"] != r["role"] or previous["work"] != r["work"]:
            raise ValueError("Cross-work duplicate")
    state = {
        "status": "post-opening development",
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source": source(),
        "panel": data,
        "workers": workers,
        "files": {},
    }
    with ProcessPoolExecutor(workers) as executor:
        jobs = [(dest, r) for r in unique.values()]
        for i, (key, result) in enumerate(zip(unique, executor.map(save, jobs), strict=True)):
            state["files"][key] = result
            if (i + 1) % 10 == 0:
                print(i + 1, len(unique), round(time.monotonic() - start, 1), flush=True)
    state["seconds"] = time.monotonic() - start
    if state["source"] != source():
        raise ValueError("Changed source during candidate generation")
    dump(dest / "manifest.json", state)
    print("Candidate pool", sha(dest / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "bank")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    build(args.dest, args.workers)
