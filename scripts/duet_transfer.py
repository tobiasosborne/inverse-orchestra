"""Post-grade transfer of the duet boundary models. Keep the four frozen predictions intact."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from experiments.duet.events import evidence
from experiments.duet.fusion import decode
from experiments.reattack.listen import audio

from .duet_data import dump, sha
from .duet_metrics import evaluate
from .duet_round import model
from .external_duet import OUT, ROOT, verify
from .external_duet_grade import average, paired, reference, window
from .reattack_round import METHODS, MODEL, freeze, predict

DEST = OUT.parent / "boundaries"
ARMS = ("grouped", *METHODS)
METRICS = ("player", "strict", "release", "violin")


@lru_cache(maxsize=1)
def fitted():
    return joblib.load(MODEL)


def infer(key):
    wav = ROOT / "audio" / (key + ".wav")
    features = ROOT / "features" / (key + ".npz")
    sources = ROOT / "sources" / (key + ".npz")
    with (
        np.load(features) as data,
        np.load(sources) as parts,
        np.load(OUT / "predictions" / features.name) as z,
    ):
        if str(data["sha256"]) != key or str(parts["sha256"]) != key or sha(wav) != key:
            raise ValueError("Mismatched audio or evidence")
        source = dict(parts)
        levels = source["levels"]
        # Rebuild Fusion from the mixture and estimates, without a second GPU run.
        x, candidates = evidence(dict(data), source, levels)
        fusion = decode(candidates, [m.estimate(x) for m in model("fusion")])
        np.testing.assert_array_equal(fusion, z["fusion"])
        variants = predict(fitted(), fusion, source, levels, audio(wav))
        target = DEST / features.name
        np.savez_compressed(target, sha256=key, grouped=z["grouped"], **variants)
    return {"sources": sha(sources), "features": sha(features), "predictions": sha(target)}


def run():
    panel = verify()
    settings = freeze("dev")
    if DEST.exists():
        raise FileExistsError("Keep the first transfer attempt")
    DEST.mkdir(parents=True)
    keys = sorted(panel)
    with ProcessPoolExecutor(4) as pool:
        files = dict(zip(keys, pool.map(infer, keys), strict=True))
    if verify() != panel or settings != freeze("dev"):
        raise ValueError("Inputs changed")
    dump(
        DEST / "inputs.json",
        {
            "original": sha(OUT / "seal.json"),
            "files": files,
            "boundary_fit": settings,
            "script": sha(Path(__file__)),
        },
    )


def grade():
    original = json.loads((OUT / "results.json").read_text())
    inputs = json.loads((DEST / "inputs.json").read_text())
    if inputs["original"] != original["seal"] or inputs["original"] != sha(OUT / "seal.json"):
        raise ValueError("Mismatched seals")
    entries = []
    for row in original["entries"]:
        ref = ROOT / "grading" / (row["id"] + ".csv")
        key = row["audio"]
        path = DEST / (key + ".npz")
        if sha(ref) != row["reference"] or sha(path) != inputs["files"][key]["predictions"]:
            raise ValueError("Changed inputs")
        truth = reference(ref)
        with np.load(path) as z:
            values = {k: evaluate(truth, window(z[k])) for k in ARMS}
        for k in ("fusion", "grouped"):
            if values[k] != row["scores"][k]:
                raise ValueError("Original grade does not reproduce")
        entries.append({**row, "scores": values})
    result = {k: {m: average(entries, k, m) for m in METRICS} for k in ARMS}
    changes = {
        k: {m: paired(result[k][m]["by_work"], result["fusion"][m]["by_work"]) for m in METRICS}
        for k in ARMS
    }
    for k, item in result.items():
        print(k, *(round(item[m]["mean"] * 100, 3) for m in METRICS))
    print("Release", changes["events"]["release"])
    print("Attacks", changes["reattack"]["player"])
    dump(
        DEST / "results.json",
        {
            "inputs": sha(DEST / "inputs.json"),
            "status": "post-grade development",
            "overall": result,
            "entries": entries,
            "vs_fusion": changes,
        },
    )


if __name__ == "__main__":
    if not (DEST / "inputs.json").exists():
        run()
    grade()
