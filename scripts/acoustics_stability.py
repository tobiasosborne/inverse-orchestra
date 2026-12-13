"""Post-evaluation sensitivity of the concert result to passage choice and donor hall."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import soundfile as sf
from numpy import mean

from experiments.acoustics import Profile, dry, mix
from experiments.acoustics.loss import Criterion, read_audio
from symphony.performance import RoomConfig
from symphony.score import Score

from .acoustics_common import OUT, ROOT, dump, finish, freeze, verified, wav
from .acoustics_fit import calibrate, methods
from .acoustics_real_fit import FITTED
from .acoustics_real_predict import PREDICTED
from .acoustics_recording import CONCERT, REAL, TEST, TRAIN, load_take, performance

SOURCES = ("stability", "fit", "recording")


def refit(job):
    files, dest, j = job
    take = load_take(files / "concert" / f"dry{j}.npz")
    target = read_audio(CONCERT, take.sample_rate, take.origin, take.samples)
    fit = calibrate([(take, target)], methods()["joint"], str(j), dest)
    print("Window", j, round(fit.initial_cost, 4), round(fit.final_cost, 4), flush=True)


def controls(fitted, singles):
    donors = {p.parent.name: Profile.load(p) for p in sorted(fitted.glob("*/joint.json"))}
    baseline = donors.pop("concert")
    choices = {
        "joint": baseline,
        "default_hall": replace(baseline, room=RoomConfig()),
        "no_late": replace(baseline, room=replace(baseline.room, wet=0.0)),
        "no_early": replace(baseline, room=replace(baseline.room, early_level=0.0)),
        "no_chairs": replace(baseline, chairs=()),
    }
    for k, donor in donors.items():
        choices["hall-" + k] = replace(baseline, room=donor.room)
    for j in range(len(TRAIN)):
        choices[f"passage-{j}"] = Profile.load(singles / f"{j}.json")
    return choices


def predict(job):
    path, dest, choices, j = job
    score = Score.load(path)
    a, b = TEST[j]
    take = dry(score, performance(), start_s=a, end_s=b)
    for key, p in choices.items():
        wav(dest / str(j) / (key + ".wav"), mix(take, p), take.sample_rate)
    print("Held out", j, flush=True)


def grade(job):
    folder, keys, j = job
    a, b = TEST[j]
    sr = performance().sample_rate
    target = read_audio(CONCERT, sr, round(a * sr), round((b - a) * sr))
    check = Criterion(target, sr)
    result = {}
    for key in keys:
        samples, fs = sf.read(folder / str(j) / (key + ".wav"), dtype="float32", always_2d=True)
        if fs != sr:
            raise ValueError("Unexpected sample rate")
        result[key] = check.measure(samples).as_dict()
    return result


def study(primary, seal, material, fitted, predictions, dest, workers):
    verified(primary, seal)
    p_spec = json.loads((primary / "freeze.json").read_text())
    verified(predictions, p_spec["settings"]["predictions"])
    prev = json.loads((predictions / "freeze.json").read_text())
    verified(material, prev["settings"]["material"])
    trained = verified(fitted, prev["settings"]["fit"])
    estimate = dest / "refit"
    score = material / "files/concert/score.json"
    files = [primary / "seal.json", CONCERT, score]
    files.extend(material / "files/concert" / f"dry{j}.npz" for j in range(len(TRAIN)))
    run = freeze(
        estimate,
        files,
        [f"{j}.json" for j in range(len(TRAIN))],
        scripts=SOURCES,
        settings={
            "previous": seal,
            "status": "post-evaluation",
            "windows": TRAIN,
            "workers": workers,
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                refit, [(material / "files", estimate / "files", j) for j in range(len(TRAIN))]
            )
        )
    refit_seal = finish(estimate, run)

    play = dest / "play"
    choices = controls(fitted / "files", estimate / "files")
    inputs = [*map(Path, trained), *map(Path, verified(estimate, refit_seal)), score]
    expect = [f"{j}/{key}.wav" for j in range(len(TEST)) for key in choices]
    run = freeze(
        play, inputs, expect, scripts=SOURCES, settings={"refit": refit_seal, "windows": TEST}
    )
    args = [(score, play / "files", choices, j) for j in range(len(TEST))]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(predict, args))
    play_seal = finish(play, run)

    final = dest / "grade"
    original = primary / "files/report.json"
    run = freeze(
        final,
        [CONCERT, original, *map(Path, verified(play, play_seal))],
        ["report.json"],
        scripts=SOURCES,
        settings={"predictions": play_seal},
    )
    first = json.loads(original.read_text())["concert"]["averages"]["joint"]["hybrid"]
    with ProcessPoolExecutor(workers) as pool:
        jobs = [(play / "files", list(choices), j) for j in range(len(TEST))]
        rows = list(pool.map(grade, jobs))
    summary = {
        key: {m: float(mean([r[key][m] for r in rows])) for m in rows[0][key]} for key in choices
    }
    if abs(first - summary["joint"]["hybrid"]) > 1e-8:
        raise ValueError("First concert playback did not reproduce")
    report = {
        "profiles": {k: p.as_dict() for k, p in choices.items()},
        "results": rows,
        "means": summary,
    }
    dump(final / "files/report.json", report)
    for k, v in summary.items():
        print(k, round(v["hybrid"], 5), round(v["power"], 5))
    finish(final, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary_seal")
    parser.add_argument("--primary", type=Path, default=OUT / "recording")
    parser.add_argument("--material", type=Path, default=REAL)
    parser.add_argument("--fit", type=Path, default=FITTED)
    parser.add_argument("--predictions", type=Path, default=PREDICTED)
    parser.add_argument("--dest", type=Path, default=ROOT / "stability")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    study(
        args.primary,
        args.primary_seal,
        args.material,
        args.fit,
        args.predictions,
        args.dest,
        args.workers,
    )
