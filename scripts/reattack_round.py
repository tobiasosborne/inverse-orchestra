"""Refine sealed duet events from anonymous mixture evidence and seal all arms."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.reattack import listen, refine, release

from .duet_candidates import sources
from .duet_data import AUDIO, dump, rows, sha
from .duet_round import folder
from .duet_round import verify as verify_fusion

OUT = Path("outputs/reattack")
MODEL = Path("runs/reattack/model.joblib")
METHODS = ("fusion", "next", "timing", "acoustic", "events", "mix", "reattack")


def freeze(role):
    fit = MODEL.with_suffix(".json")
    record = json.loads(fit.read_text())
    if sha(MODEL) != record["sha256"] or record["train"] != [r["sha256"] for r in rows("train")]:
        raise ValueError("Unverified model")
    files = [
        Path(__file__),
        Path("scripts/reattack_fit.py"),
        *Path("experiments/reattack").glob("*.py"),
    ]
    if record["script"] != sha(files[1]):
        raise ValueError("Changed fit script")
    original = verify_fusion(role)
    return {
        "role": role,
        "code": {p.name: sha(p) for p in files},
        "model": record["sha256"],
        "fit": sha(fit),
        "fusion": sha(folder(role) / "seal.json"),
        "inputs": sorted(original["files"]),
        "primary": "events",
        "secondary": "reattack",
    }


def predict(models, fusion, s, levels, audio):
    follow = fusion.copy()
    violin = follow[:, 3] == 1
    if violin.any():
        nxt = release.gaps(follow[violin])[:, 0]
        follow[violin, 1] = np.where(nxt < 6, follow[violin, 0] + nxt, follow[violin, 1])
    kwargs = {"s": s, "levels": levels}
    results = {
        "fusion": fusion,
        "next": follow,
        "timing": refine(models, fusion),
        "acoustic": refine(models, fusion, **kwargs, control=True),
        "events": refine(models, fusion, **kwargs),
        "mix": refine(models, fusion, **kwargs, audio=audio, recover=True, control=True),
        "reattack": refine(models, fusion, **kwargs, audio=audio, recover=True),
    }
    for name in METHODS[:5]:
        np.testing.assert_array_equal(results[name][:, [0, 2, 3]], fusion[:, [0, 2, 3]])
    return results


def run(role):
    dest = OUT / role
    if dest.exists():
        raise FileExistsError("Preserving existing predictions")
    frozen = freeze(role)
    dump(dest / "freeze.json", frozen)
    models = joblib.load(MODEL)
    files = {}
    for key in frozen["inputs"]:
        with np.load(folder(role) / "predictions" / (key + ".npz")) as z:
            fusion = z["fusion"]
        _, split, energy = sources(key)
        result = predict(
            models, fusion, split, energy["levels"], listen.audio(AUDIO / (key + ".wav"))
        )
        path = dest / (key + ".npz")
        with path.open("xb") as f:
            np.savez_compressed(f, sha256=key, **result)
        files[key] = sha(path)
        print(key[:9], len(fusion), len(result["reattack"]), flush=True)
    if frozen != freeze(role):
        raise ValueError("Inputs changed during inference")
    seal = dest / "seal.json"
    dump(seal, {"freeze": sha(dest / "freeze.json"), "files": files})
    print("Predictions", sha(seal), flush=True)


def verify(role):
    dest = OUT / role
    seal = json.loads((dest / "seal.json").read_text())
    f = dest / "freeze.json"
    if sha(f) != seal["freeze"] or json.loads(f.read_text()) != freeze(role):
        raise ValueError("Inputs changed since prediction")
    if sorted(seal["files"]) != json.loads(f.read_text())["inputs"]:
        raise ValueError("Incomplete panel")
    for key, digest in seal["files"].items():
        path = dest / (key + ".npz")
        if sha(path) != digest:
            raise ValueError("Changed predictions")
        with np.load(path) as z, np.load(folder(role) / "predictions" / path.name) as baseline:
            if str(z["sha256"]) != key or any(name not in z for name in METHODS):
                raise ValueError("Missing or mismatched predictions")
            np.testing.assert_array_equal(z["fusion"], baseline["fusion"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("dev", "test"))
    run(parser.parse_args().role)
