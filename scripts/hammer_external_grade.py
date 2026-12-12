"""Release solo piano labels only after checking the whole transfer estimate archive."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from experiments.hammer.network import note_array

from .duet_data import dump, sha
from .duet_metrics import pair, summary
from .external_duet_grade import paired, reference, window
from .fetch import download
from .hammer_adapt import BUDGETS, REPEATS
from .hammer_external import verify
from .hammer_panel import DEST, ROOT, url

MODES = ("scratch", "real", "pretrained")


def families():
    groups = {k: [k] for k in ("native", "amplitude", "complex")}
    for size in BUDGETS:
        for mode in MODES:
            prefix = size if mode == "real" else f"{size}-{mode}"
            for suffix in ("", "_add"):
                groups[size + "-" + mode + suffix] = [
                    f"{prefix}-{seed}{suffix}" for seed in REPEATS
                ]
    return groups


def metrics(truth, hits):
    events = window(note_array(hits))
    return {
        str(ms): summary(len(pair(truth, events, tol=ms / 1000)), len(events), len(truth))
        for ms in (100, 50)
    }


def recording(item):
    key, meta = item
    id_ = meta["id"]
    f = download(url(id_) + ".csv", ROOT / "grading" / (id_ + ".csv"))
    truth = reference(f)
    if np.any(truth[:, 3] != 0):
        raise ValueError(f"Unexpected ensemble {id_}")
    with np.load(DEST / (key + ".npz")) as z:
        names = {n for group in families().values() for n in group}
        if str(z["sha256"]) != key or set(z.files) != names | {"sha256"}:
            raise ValueError("Incomplete panel estimates")
        scores = {name: metrics(truth, z[name]) for name in sorted(names)}
    return {**meta, "key": key, "reference": sha(f), "count": len(truth), "scores": scores}


def aggregate(rows, ms):
    composers = sorted({r["composer"] for r in rows})
    overall = {}
    for name, members in families().items():
        values = {
            r["id"]: float(np.mean([r["scores"][k][ms]["f1"] for k in members])) for r in rows
        }
        overall[name] = {
            "mean": float(np.mean(list(values.values()))),
            "by_work": values,
            "by_composer": {
                c: float(np.mean([values[r["id"]] for r in rows if r["composer"] == c]))
                for c in composers
            },
        }
    comparisons = {}
    for n in BUDGETS:
        for suffix in ("", "_add"):
            target = overall[n + "-pretrained" + suffix]["by_work"]
            comparisons[n + suffix] = paired(target, overall[n + "-real" + suffix]["by_work"])
    return {"scores": overall, "comparisons": comparisons}


def grade():
    panel = verify()
    lock = ROOT / "grading/lock.json"
    frozen = {"seal": sha(DEST / "seal.json"), "grade": sha(Path(__file__))}
    if lock.exists():
        if json.loads(lock.read_text()) != frozen:
            raise ValueError("Releasing labels against different sources")
    else:
        dump(lock, frozen)
    with ThreadPoolExecutor(5) as pool:
        rows = sorted(pool.map(recording, panel.items()), key=lambda r: r["id"])
    if verify() != panel:
        raise ValueError("Changed inputs")
    values = {ms: aggregate(rows, ms) for ms in ("100", "50")}
    result = {
        **frozen,
        "entries": rows,
        "overall": values,
        "failed": json.loads((DEST / "seal.json").read_text())["failed"],
    }
    file = DEST / "results.json"
    if file.exists() and json.loads(file.read_text()) != result:
        raise ValueError("Different results")
    if not file.exists():
        dump(file, result)
    print("Attacks", sum(r["count"] for r in rows), "failures", result["failed"])
    for k, item in values["100"]["scores"].items():
        print(k, round(item["mean"] * 100, 3), round(values["50"]["scores"][k]["mean"] * 100, 3))
    for k, v in values["100"]["comparisons"].items():
        print(k, round(v["delta"] * 100, 3), v["interval"], v["wins"], v["losses"])
    print("Report", sha(file))


if __name__ == "__main__":
    grade()
