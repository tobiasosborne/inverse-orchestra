"""Freeze models and save anonymous quartet predictions. No test score access."""

import argparse
import json
import os
import resource
import subprocess
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from experiments.quartet.export import QuartetEdition, baseline, export, validator

from .quartet_data import AUDIO, CACHE, FEATURES, GRADING, OUT, PANEL, ROSTER, digest, dump, items

ARMS = ("baseline", "clock", "linked", "accents")
PRIMARY = "linked"
STUDY = OUT.parent / "development"
PROTOCOL = Path("benchmarks/quartet_clock.md")


def source():
    folders = ["experiments/quartet", "strings", "orchestra", "edition"]
    paths = [f for root in folders for f in Path(root).glob("*.py")]
    paths.extend(
        Path("scripts") / (f"quartet_{name}.py")
        for name in (
            "data",
            "train",
            "models",
            "fit",
            "edges",
            "values",
            "links",
            "reference",
            "round",
        )
    )
    paths.extend([PROTOCOL, Path("scripts/models.sha256"), Path("scripts/strings_grade.py")])
    return {str(f): digest(f) for f in sorted(paths)}


def model_path(dev):
    return CACHE / ("study.joblib" if dev else "final.joblib")


def model_info(dev):
    model = model_path(dev)
    info = json.loads(model.with_suffix(".json").read_text())
    roles = ["train"] if dev else ["train", "dev"]
    truth = {}
    for role in roles:
        for record in items(role):
            truth.setdefault(record["sha256"], record["reference"])
    if info["inputs"] != truth or info["roles"] != roles or info["sha256"] != digest(model):
        raise ValueError("Unexpected local fit")
    if set(info["inputs"]) & {r["sha256"] for r in items("test")}:
        raise ValueError("Cross-panel overlap")
    return info


def targets(dev):
    keys = sorted({r["sha256"] for r in items("dev" if dev else "test")})
    if len(keys) != (37 if dev else 79):
        raise ValueError("Incorrect number of test inputs")
    return keys


def feature_manifest(dev):
    result = {}
    for key in targets(dev):
        if digest(AUDIO / (key + ".wav")) != key:
            raise ValueError("Changed audio")
        for suffix in (".npz", "-edge.npz"):
            f = FEATURES / (key + suffix)
            if suffix == ".npz" or f.exists():
                result[f.name] = digest(f)
    return result


def protocol(dev):
    return {
        "panel": digest(PANEL),
        "source": source(),
        "model": model_info(dev),
        "features": feature_manifest(dev),
        "methods": list(ARMS),
        "primary": PRIMARY,
    }


def freeze(dev):
    out = STUDY if dev else OUT
    if out.exists() or GRADING.exists():
        raise FileExistsError("Preserve the previous round or work in a clean checkout")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise RuntimeError("Commit or isolate edits before freezing")
    subprocess.run(
        ["git", "diff", "--exit-code", "3bb7558", "--", "strings", "edition", "orchestra"],
        check=True,
    )
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    state = protocol(dev)
    state["git"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dump(out / "freeze.json", state)
    print("Freeze", digest(out / "freeze.json"), flush=True)


def validate(dev):
    out = STUDY if dev else OUT
    expected = json.loads((out / "freeze.json").read_text())
    expected.pop("git")
    if protocol(dev) != expected:
        raise ValueError("Changed code, model, input or features")


@lru_cache(maxsize=1)
def decoder(dev):
    # The runner reads only the verified model fitted locally in this workspace.
    return joblib.load(model_path(dev))


def load_features(key, edge=False):
    f = FEATURES / (key + ("-edge.npz" if edge else ".npz"))
    if edge and not f.exists():
        return None
    with np.load(f) as z:
        if str(z["sha256"]) != key:
            raise ValueError("Cache mismatch")
        return dict(z)


def decisions(arm, key, dev, dest):
    if arm == "baseline":
        return baseline(AUDIO / (key + ".wav"), FEATURES, ROSTER, dest)
    model = decoder(dev)
    d = load_features(key)
    if arm == "clock":
        score, ledger, rank = model.original.predict(d)
    elif arm in ("linked", "accents"):
        rank = (model.original if arm == "linked" else model).rank(d)
        score, ledger = model.decode(d, rank[0][0], load_features(key, edge=True))
    else:
        raise ValueError("Unknown decoder")
    ed = QuartetEdition(score, rank[0][0], d["env"])
    result = export(ed, ledger, dest)
    result["paths"] = [
        {"meter": p.meter, "bars": p.bars, "pulses": len(p.times) - 1, "score": v}
        for p, v in rank[:10]
    ]
    result["times"] = rank[0][0].times.tolist()
    result["quarters"] = score.grid.times.tolist()
    result["mode"] = score.mode
    result["triplets"] = sorted(score.grid.tuplets)
    return result


def run(task):
    key, dev, arm = task
    out = STUDY if dev else OUT
    folder = out / "predictions" / key / arm
    f = folder / "run.json"
    if f.exists():
        return
    if folder.exists():
        raise FileExistsError(f"Unfinished run at {folder}")
    folder.mkdir(parents=True)
    dest = folder / "score.musicxml"
    start = time.monotonic()
    try:
        record = decisions(arm, key, dev, dest)
        record["xml"] = digest(dest)
    except Exception as exc:  # noqa: BLE001 - retain and count all prediction and export failures
        record = {"failure": str(exc), "trace": traceback.format_exc()}
    record.update(
        audio=key,
        method=arm,
        seconds=time.monotonic() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    dump(f, record)
    print(key[:9], arm, round(record["seconds"], 2), record.get("failure", "ok"), flush=True)


def files(out):
    return {
        str(f.relative_to(out)): digest(f) for f in (out / "predictions").rglob("*") if f.is_file()
    }


def predict(dev):
    out = STUDY if dev else OUT
    if GRADING.exists() or (out / "seal.json").exists():
        raise FileExistsError("Round closed")
    validate(dev)
    validator()
    start = time.monotonic()
    tasks = [(key, dev, arm) for key in targets(dev) for arm in ARMS]
    workers = int(os.environ.get("QUARTET_WORKERS", "6"))
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run, tasks))
    validate(dev)
    dump(
        out / "seal.json",
        {
            "files": files(out),
            "freeze": digest(out / "freeze.json"),
            "seconds": time.monotonic() - start,
            "workers": workers,
        },
    )
    print("Seal", digest(out / "seal.json"), flush=True)


def verify(dev):
    out = STUDY if dev else OUT
    validate(dev)
    state = json.loads((out / "seal.json").read_text())
    if state["freeze"] != digest(out / "freeze.json") or state["files"] != files(out):
        raise ValueError("Predictions changed")
    for key in targets(dev):
        for arm in ARMS:
            folder = out / "predictions" / key / arm
            record = json.loads((folder / "run.json").read_text())
            if record["audio"] != key or record["method"] != arm:
                raise ValueError("Unmatched result")
            if "failure" not in record and record["xml"] != digest(folder / "score.musicxml"):
                raise ValueError("Export changed")
    return state


if __name__ == "__main__":
    commands = {"freeze": freeze, "predict": predict, "verify": verify}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=commands)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    commands[args.step](args.dev)
