"""Post-evaluation concert control without detected attack times or dynamics."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.acoustics import Profile, dry, mix
from experiments.acoustics.loss import Criterion, read_audio
from symphony.score import Score

from .acoustics_common import OUT, ROOT, dump, finish, freeze, verified, wav
from .acoustics_fit import calibrate, methods
from .acoustics_recording import CONCERT, REAL, TEST, TRAIN, performance

SOURCES = ["written", "fit", "recording"]


def neutral():
    cfg = performance(True)
    return replace(cfg, toggles=replace(cfg.toggles, use_score_velocities=False))


def take_of(score, span):
    return dry(score, neutral(), start_s=span[0], end_s=span[1])


def train(job):
    ledger, folder, arm = job
    score = Score.load(ledger)
    pairs = []
    for i, span in enumerate(TRAIN):
        take = take_of(score, span)
        if i == 0 and arm == "joint":
            # A separate invariance check. Disturb only the acoustic
            # metadata that written readback promises to ignore.
            redacted = replace(
                score,
                attacks=tuple(
                    replace(
                        a, start=0.1, end=0.2, velocity=4, confidence=0.01, affinity=0.01, source=-1
                    )
                    for a in score.attacks
                ),
            )
            other = take_of(redacted, span)
            if set(take.stems) != set(other.stems) or any(
                not np.array_equal(x, other.stems[k]) for k, x in take.stems.items()
            ):
                raise ValueError("Leaked performance data in written playback")
            print("Redaction preserved all", len(take.stems), "dry stems", flush=True)
        y = read_audio(CONCERT, take.sample_rate, take.origin, take.samples)
        pairs.append((take, y))
    result = calibrate(pairs, methods()["joint"], arm, folder)
    print(arm, result.initial_cost, result.final_cost, flush=True)


def play(job):
    ledger, folder, choices, j = job
    take = take_of(Score.load(ledger), TEST[j])
    for name, p in choices.items():
        wav(folder / name / f"{j}.wav", mix(take, p), take.sample_rate)
    print("Predicted", j, flush=True)


def run(ledger, recording, seal, dest):
    verified(recording, seal)
    trained = dest / "fit"
    settings = {
        "previous": seal,
        "status": "post-evaluation",
        "config": neutral().to_dict(),
        "windows": TRAIN,
    }
    receipt = freeze(
        trained,
        [recording / "seal.json", ledger, CONCERT],
        ["joint.json", "sham.json"],
        scripts=SOURCES,
        settings=settings,
    )
    jobs = [(ledger, trained / "files", k) for k in ("joint", "sham")]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(train, jobs))
    fit_seal = finish(trained, receipt)

    predictions = dest / "play"
    choices = {k: Profile.load(trained / "files" / (k + ".json")) for k in ("joint", "sham")}
    policy = json.loads((trained / "files/joint.trace.json").read_text())
    choices["level"] = Profile.from_dict(policy["level_only"])
    paths = [f"{k}/{j}.wav" for k in choices for j in range(len(TEST))]
    receipt = freeze(
        predictions,
        [ledger, *map(Path, verified(trained, fit_seal))],
        paths,
        scripts=SOURCES,
        settings={"fit": fit_seal, "test": TEST},
    )
    jobs = [(ledger, predictions / "files", choices, j) for j in range(len(TEST))]
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(play, jobs))
    prediction_seal = finish(predictions, receipt)

    grade = dest / "grade"
    receipt = freeze(
        grade,
        [CONCERT, *map(Path, verified(predictions, prediction_seal))],
        ["report.json"],
        scripts=SOURCES,
        settings={"predictions": prediction_seal},
    )
    results = []
    sr = neutral().sample_rate
    for j, (a, b) in enumerate(TEST):
        target = read_audio(CONCERT, sr, round(a * sr), round((b - a) * sr))
        check = Criterion(target, sr)
        row = {}
        for name in choices:
            samples, rate = sf.read(
                predictions / "files" / name / f"{j}.wav", dtype="float32", always_2d=True
            )
            if rate != sr:
                raise ValueError("Unexpected sample rate")
            row[name] = check.measure(samples).as_dict()
        results.append(row)
    report = {
        arm: {k: np.mean([r[arm][k] for r in results]) for k in results[0][arm]} for arm in choices
    }
    dump(grade / "files/report.json", {"windows": results, "averages": report})
    for arm, m in report.items():
        print(arm, round(m["hybrid"], 5), round(m["power"], 5))
    finish(grade, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary_seal")
    parser.add_argument("--primary", type=Path, default=OUT / "recording")
    parser.add_argument("--material", type=Path, default=REAL)
    parser.add_argument("--dest", type=Path, default=ROOT / "written")
    args = parser.parse_args()
    run(args.material / "files/concert/score.json", args.primary, args.primary_seal, args.dest)
