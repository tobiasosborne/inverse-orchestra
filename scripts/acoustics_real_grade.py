"""Measure profile transfer to sealed later passages, with identical score content."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.acoustics.loss import CHECK_RESOLUTIONS, Criterion, read_audio

from .acoustics_common import OUT, dump, finish, freeze, verified
from .acoustics_real_predict import PREDICTED
from .acoustics_recording import REAL, performance


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def grade(job):
    files, window, recording = job
    name = window["session"]
    root = files / name / str(window["index"])
    sr = performance().sample_rate
    target = read_audio(recording, sr, window["origin"], window["samples"])
    standard = Criterion(target, sr)
    check = Criterion(target, sr, windows=CHECK_RESOLUTIONS)
    scores = {}
    foreign = {}
    for path in sorted(root.glob("*.wav")):
        y, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate != sr:
            raise ValueError("Playback sample rate changed")
        row = standard.measure(y).as_dict()
        row["alternate_power"] = check.measure(y).power
        if path.stem.startswith("foreign-"):
            foreign[path.stem.removeprefix("foreign-")] = row
        else:
            scores[path.stem] = row
    scores["foreign"] = average(list(foreign.values()))
    return {
        "name": name,
        "start_s": window["origin"] / sr,
        "duration_s": window["samples"] / sr,
        "arms": scores,
        "foreign_profiles": foreign,
    }


def summarize(group):
    scores = {arm: average([r["arms"][arm] for r in group]) for arm in group[0]["arms"]}
    results = {}
    for arm in scores:
        primary = "readback-joint" if arm.startswith("readback-") else "joint"
        results[arm] = {}
        for metric in ("signed", "power", "hybrid", "alternate_power", "shape"):
            delta = [r["arms"][arm][metric] - r["arms"][primary][metric] for r in group]
            results[arm][metric] = {
                "difference": float(np.mean(delta)),
                "wins": sum(d > 0 for d in delta),
                "ties": sum(d == 0 for d in delta),
                "losses": sum(d < 0 for d in delta),
            }
    return {"averages": scores, "comparisons": results}


def run(material, predictions, prediction_seal, dest, workers):
    outputs = verified(predictions, prediction_seal)
    spec = json.loads((predictions / "freeze.json").read_text())
    verified(material, spec["settings"]["material"])
    index = material / "files/index.json"
    panel = json.loads(index.read_text())
    audio = {row["name"]: Path(row["audio"]) for row in panel}
    files = predictions / "files"
    windows = json.loads((files / "index.json").read_text())
    jobs = [(files, row, audio[row["session"]]) for row in windows]
    inputs = [
        predictions / "seal.json",
        material / "seal.json",
        index,
        *map(Path, outputs),
        *audio.values(),
    ]
    receipt = freeze(
        dest,
        inputs,
        ["report.json"],
        scripts=["recording", "real_grade", "real_predict"],
        settings={"predictions": prediction_seal, "workers": workers},
    )
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(grade, jobs))
    report = {"predictions": prediction_seal, "windows": rows}
    for panel, concert in (("bsed", False), ("concert", True)):
        group = [r for r in rows if (r["name"] == "concert") == concert]
        report[panel] = summarize(group)
        print(panel, len(group))
        for arm, s in report[panel]["averages"].items():
            print(
                arm,
                " ".join(
                    f"{key} {s[key]:.5f}"
                    for key in ("hybrid", "signed", "power", "shape", "alternate_power")
                ),
            )
    dump(dest / "files/report.json", report)
    finish(dest, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("--material", type=Path, default=REAL)
    parser.add_argument("--predictions", type=Path, default=PREDICTED)
    parser.add_argument("--dest", type=Path, default=OUT / "recording")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    run(args.material, args.predictions, args.prediction_seal, args.dest, args.workers)
