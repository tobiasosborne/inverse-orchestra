"""Post-evaluation check of whether temporal alignment matters across several shifts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.acoustics import Profile, dry, mix
from experiments.acoustics.loss import Criterion, read_audio
from experiments.acoustics.native import fit_reference
from symphony.score import Score

from .acoustics_common import OUT, ROOT, dump, finish, freeze, verified, wav
from .acoustics_fit import calibrate, methods
from .acoustics_real_predict import PREDICTED
from .acoustics_recording import REAL, load_take, performance

# The first study already used a 38.2% rotation. Add three more,
# distributed across the other quarters of the calibration interval.
SHIFTS = (0.17, 0.61, 0.83)
SOURCES = ["shifts", "fit", "recording"]


def refit(job):
    files, output, record, j = job
    name = record["name"]
    pairs = []
    for i in range(len(record["train"])):
        take = load_take(files / name / f"dry{i}.npz")
        target = read_audio(record["audio"], take.sample_rate, take.origin, take.samples)
        pairs.append((take, np.roll(target, round(len(target) * SHIFTS[j]), axis=0)))
    try:
        result = calibrate(pairs, methods()["joint"], str(j), output / name)
    except ValueError as exc:
        if not str(exc).startswith("Cached and native costs disagree"):
            raise
        # The compressed spectrum can magnify float32 differences in
        # silent frames. Keep the guard and repeat every trial natively.
        print("Native retry", name, SHIFTS[j], exc, flush=True)
        result = fit_reference(pairs, settings=methods()["joint"])
        result.profile.save(output / name / f"{j}.json")
        dump(output / name / f"{j}.trace.json", {**result.as_dict(), "native_retry": str(exc)})
    print(name, SHIFTS[j], round(result.final_cost, 5), flush=True)


def play(job):
    files, trained, out, record, i = job
    name = record["name"]
    a, b = record["test"][i]
    score = Score.load(files / name / "score.json")
    take = dry(score, performance(), start_s=a, end_s=b)
    for j in range(len(SHIFTS)):
        profile = Profile.load(trained / name / f"{j}.json")
        wav(out / name / f"{i}-{j}.wav", mix(take, profile), take.sample_rate)


def compare(job):
    files, window, recording = job
    name, i = window["session"], window["index"]
    sr = performance().sample_rate
    target = read_audio(recording, sr, window["origin"], window["samples"])
    values = Criterion(target, sr)
    row = {"name": name, "index": i, "shifts": []}
    for j in range(len(SHIFTS)):
        samples, rate = sf.read(files / name / f"{i}-{j}.wav", dtype="float32", always_2d=True)
        if rate != sr:
            raise ValueError("Unexpected rate")
        row["shifts"].append(values.measure(samples).as_dict())
    return row


def study(primary, seal, material, predictions, dest, workers):
    verified(primary, seal)
    p_spec = json.loads((primary / "freeze.json").read_text())
    verified(predictions, p_spec["settings"]["predictions"])
    prev = json.loads((predictions / "freeze.json").read_text())
    inputs = verified(material, prev["settings"]["material"])
    panel = json.loads((material / "files/index.json").read_text())
    audio = {r["name"]: Path(r["audio"]) for r in panel}
    prior = primary / "files/report.json"

    train = dest / "fit"
    expected = [f"{name}/{j}.json" for name in audio for j in range(len(SHIFTS))]
    run = freeze(
        train,
        [primary / "seal.json", *map(Path, inputs), *audio.values()],
        expected,
        scripts=SOURCES,
        settings={
            "previous": seal,
            "status": "post-evaluation",
            "shifts": list(SHIFTS),
            "workers": workers,
        },
    )
    jobs = [
        (material / "files", train / "files", record, j)
        for record in panel
        for j in range(len(SHIFTS))
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(refit, jobs))
    refit_seal = finish(train, run)

    forecasts = dest / "play"
    expected = [
        f"{r['name']}/{i}-{j}.wav"
        for r in panel
        for i in range(len(r["test"]))
        for j in range(len(SHIFTS))
    ]
    ledgers = [material / "files" / r["name"] / "score.json" for r in panel]
    run = freeze(
        forecasts,
        [*map(Path, verified(train, refit_seal)), *ledgers],
        expected,
        scripts=SOURCES,
        settings={"refit": refit_seal},
    )
    jobs = [
        (material / "files", train / "files", forecasts / "files", r, i)
        for r in panel
        for i in range(len(r["test"]))
    ]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(play, jobs))
    prediction_seal = finish(forecasts, run)

    index = predictions / "files/index.json"
    grade = dest / "grade"
    run = freeze(
        grade,
        [prior, index, *audio.values(), *map(Path, verified(forecasts, prediction_seal))],
        ["report.json"],
        scripts=SOURCES,
        settings={"forecasts": prediction_seal},
    )
    slots = json.loads(index.read_text())
    jobs = [(forecasts / "files", w, audio[w["session"]]) for w in slots]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(compare, jobs))
    old = json.loads(prior.read_text())["windows"]
    for row, w, earlier in zip(rows, slots, old, strict=True):
        if earlier["name"] != row["name"] or w["origin"] != round(
            earlier["start_s"] * performance().sample_rate
        ):
            raise ValueError("Unmatched window")
        row["shifts"].append(earlier["arms"]["sham"])
        row["joint"] = earlier["arms"]["joint"]
    dump(grade / "files/report.json", {"shifts": [*SHIFTS, 0.38196601125], "windows": rows})
    finish(grade, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary_seal")
    parser.add_argument("--primary", type=Path, default=OUT / "recording")
    parser.add_argument("--material", type=Path, default=REAL)
    parser.add_argument("--predictions", type=Path, default=PREDICTED)
    parser.add_argument("--dest", type=Path, default=ROOT / "timing")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    study(args.primary, args.primary_seal, args.material, args.predictions, args.dest, args.workers)
