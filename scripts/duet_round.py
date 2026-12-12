"""Blind mixture inference. Hash the component evidence and all event lists before grading."""

import argparse
import json
import subprocess
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from experiments.duet.fusion import decode

from .duet_candidates import CANDIDATES, data, direct_data
from .duet_data import AUDIO, CACHE, GRADING, OUT, ROOT, dump, rows, sha
from .duet_energy import ENERGY
from .duet_listen import MODEL, SPLIT

METHODS = ("register", "grouped", "separated", "direct", "fusion")
FILES = (
    ["experiments/duet/" + s + ".py" for s in ("separate", "events", "auditory", "fusion")]
    + [
        "scripts/duet_" + s + ".py"
        for s in (
            "data",
            "train",
            "energy",
            "listen",
            "candidates",
            "fit",
            "round",
            "reference",
            "metrics",
        )
    ]
    + ["benchmarks/duet.md", "orchestra/listen.py", "scripts/models.sha256"]
)


def folder(role):
    return OUT if role == "test" else OUT.parent / "development"


def manifest(role):
    train = [r["sha256"] for r in rows("train")]
    targets = sorted(r["sha256"] for r in rows(role))
    all_keys = [r["sha256"] for section in ("train", "dev", "test") for r in rows(section)]
    if len(set(all_keys)) != 60:
        raise ValueError("Duplicate audio")
    models = {"separator": sha(MODEL)}
    if models["separator"] != json.loads(MODEL.with_name("fit.json").read_text())["sha256"]:
        raise ValueError("Separator mismatch")
    for name in ("direct", "fusion"):
        record = json.loads((ROOT / (name + ".json")).read_text())
        model = ROOT / (name + ".joblib")
        models[name] = sha(model)
        if record["sha256"] != models[name] or train != record["inputs"]:
            raise ValueError("Stale fitted model")
    files = {}
    for key in targets:
        if sha(AUDIO / (key + ".wav")) != key:
            raise ValueError("Mixture changed")
        files[key] = {f.name: sha(f / (key + ".npz")) for f in (CACHE, ENERGY, SPLIT, CANDIDATES)}
    return {
        "role": role,
        "code": {f: sha(Path(f)) for f in FILES},
        "models": models,
        "partition": {k: sha(ROOT / (k + ".json")) for k in ("train", "dev", "test")},
        "features": files,
    }


@lru_cache(maxsize=2)
def model(name):
    if name not in ("fusion", "direct"):
        raise ValueError("Invalid model")
    return joblib.load(ROOT / (name + ".joblib"))


def predict(key):
    sample = data(key)
    result = {name: sample[name] for name in METHODS[:3]}
    for method, source in (("direct", direct_data(key)), ("fusion", sample)):
        matrix = source["x"]
        stats = [player.estimate(matrix) for player in model(method)]
        result[method] = decode(source["candidates"], stats)
    return result


def run(role):
    start = time.monotonic()
    out = folder(role)
    if out.exists() or GRADING.exists():
        raise FileExistsError("Preserving the frozen run")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise RuntimeError("Commit or isolate changes first")
    settings = manifest(role)
    dump(out / "freeze.json", settings)
    files = {}
    for key in settings["features"]:
        f = out / "predictions" / (key + ".npz")
        f.parent.mkdir(parents=True, exist_ok=True)
        try:
            result = predict(key)
        except Exception as exc:  # noqa: BLE001 - mark a failed performance before grading
            result = {k: np.empty((0, 4)) for k in METHODS}
            result["failed"] = str(exc)
        np.savez_compressed(f, sha256=key, **result)
        files[key] = sha(f)
        print(key[:9], len(result["fusion"]), flush=True)
    if settings != manifest(role):
        raise ValueError("Inputs changed during inference")
    seal = out / "seal.json"
    dump(
        seal,
        {
            "freeze": sha(out / "freeze.json"),
            "files": files,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "seconds": time.monotonic() - start,
        },
    )
    print("Predictions", sha(seal))


def verify(role):
    out = folder(role)
    seal = json.loads((out / "seal.json").read_text())
    freeze = out / "freeze.json"
    expected = manifest(role)
    if sha(freeze) != seal["freeze"] or expected != json.loads(freeze.read_text()):
        raise ValueError("Changed inputs")
    if sorted(seal["files"]) != sorted(expected["features"]):
        raise ValueError("Missing predicted clip")
    for key, h in seal["files"].items():
        f = out / "predictions" / (key + ".npz")
        if sha(f) != h:
            raise ValueError("Changed events")
        with np.load(f) as z:
            if str(z["sha256"]) != key or any(name not in z for name in METHODS):
                raise ValueError("Unmatched predictions")
    return seal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["predict", "verify"])
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    (verify if args.step == "verify" else run)("dev" if args.dev else "test")
