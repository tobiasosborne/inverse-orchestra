"""Render held-out passages without consulting their recorded samples."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.acoustics import Profile, dry, mix
from symphony.score import Score

from .acoustics_common import ROOT, dump, finish, freeze, stats, verified, wav
from .acoustics_predict import profiles
from .acoustics_real_fit import FITTED
from .acoustics_recording import REAL, performance

PREDICTED = ROOT / "recording-predictions"
READBACK = ("level", "joint")


def policies(files, session):
    # Contrast the concert with a fixed foreign recording. For a BSED
    # take use the next performance of the same excerpt, cyclically.
    other = "11-1" if session == "concert" else f"{session[:2]}-{int(session[-1]) % 4 + 1}"
    known = profiles(files, session, other)
    # Keep the receiving recorder gain and color in this comparison.
    # All three foreign profiles of the same excerpt contribute equally.
    alternatives = (
        [f"{session[:2]}-{v}" for v in range(1, 5)] if session != "concert" else ["11-1", "12-1"]
    )
    for name in alternatives:
        if name == session:
            continue
        donor = Profile.load(files / name / "joint.json")
        known["foreign-" + name] = replace(known["joint"], room=donor.room, chairs=donor.chairs)
    return known


def predict(job):
    files, out, entry, mixes, index = job
    start = time.monotonic()
    name = entry["name"]
    a, b = entry["test"][index]
    score = Score.load(files / name / "score.json")
    folder = out / name / str(index)
    take = dry(score, performance(), start_s=a, end_s=b)
    if take.score_sha256 != entry["score_sha256"]:
        raise ValueError("Changed evaluation score")
    for arm, profile in mixes.items():
        wav(folder / (arm + ".wav"), mix(take, profile), take.sample_rate)
    # Reuse the written score's clock, velocities and durations only.
    # The studio parameters are exactly those learned on performance mode.
    strict = dry(score, performance(True), start_s=a, end_s=b)
    if strict.score_sha256 != take.score_sha256 or strict.samples != take.samples:
        raise ValueError("Timing control changed the edition or playback window")
    for arm in READBACK:
        wav(folder / ("readback-" + arm + ".wav"), mix(strict, mixes[arm]), strict.sample_rate)
    stats_for_window = {
        "session": name,
        "index": index,
        "origin": take.origin,
        "samples": take.samples,
        "score_sha256": take.score_sha256,
        "elapsed_s": time.monotonic() - start,
        **stats(),
    }
    print(name, index, round(stats_for_window["elapsed_s"], 1), flush=True)
    return stats_for_window


def run(material, fit, fit_seal, dest, workers):
    checked = verified(fit, fit_seal)
    info = json.loads((fit / "freeze.json").read_text())
    material_seal = info["settings"]["training"]
    verified(material, material_seal)
    index = material / "files/index.json"
    panel = json.loads(index.read_text())
    mixes = {row["name"]: policies(fit / "files", row["name"]) for row in panel}
    expected = ["index.json", "profiles.json"]
    jobs = []
    for entry in panel:
        name = entry["name"]
        arms = [*mixes[name], *("readback-" + k for k in READBACK)]
        for j in range(len(entry["test"])):
            expected.extend(f"{name}/{j}/{arm}.wav" for arm in arms)
            jobs.append((material / "files", dest / "files", entry, mixes[name], j))
    inputs = [fit / "seal.json", material / "seal.json", index, *map(Path, checked)]
    inputs.extend(material / "files" / row["name"] / "score.json" for row in panel)
    run = freeze(
        dest,
        inputs,
        expected,
        scripts=["fit", "predict", "recording", "real_fit", "real_predict"],
        settings={
            "fit": fit_seal,
            "material": material_seal,
            "config": performance().to_dict(),
            "readback": performance(True).to_dict(),
            "workers": workers,
        },
    )
    dump(
        dest / "files/profiles.json",
        {k: {name: p.as_dict() for name, p in v.items()} for k, v in mixes.items()},
    )
    with ProcessPoolExecutor(workers) as pool:
        report = list(pool.map(predict, jobs))
    dump(dest / "files/index.json", report)
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_seal")
    parser.add_argument("--material", type=Path, default=REAL)
    parser.add_argument("--fit", type=Path, default=FITTED)
    parser.add_argument("--dest", type=Path, default=PREDICTED)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    run(args.material, args.fit, args.fit_seal, args.dest, args.workers)
