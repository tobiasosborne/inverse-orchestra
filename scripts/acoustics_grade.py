"""Measure sealed studio playbacks against unused synthetic targets."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.acoustics import Profile, dry, monaural
from experiments.acoustics.loss import CHECK_RESOLUTIONS, Criterion
from symphony.score import Score

from .acoustics_common import CASES, OUT, ROOT, config, dump, finish, freeze, stats, verified
from .acoustics_predict import HELD


def load(file):
    samples, sr = sf.read(file, dtype="float32", always_2d=True)
    if sr != config().sample_rate:
        raise ValueError(f"Unexpected sample rate: {file}")
    return samples


def compare(job):
    files, material, case, song, names = job
    start = time.monotonic()
    target = load(material / case / (song + ".wav"))
    sr = config().sample_rate
    primary = Criterion(target, sr)
    check = Criterion(target, sr, windows=CHECK_RESOLUTIONS)
    report = {}
    for name in names:
        y = load(files / case / song / (name + ".wav"))
        values = primary.measure(y).as_dict()
        values["alternate_power"] = check.measure(y).power
        values["peak"] = float(np.max(abs(y)))
        report[name] = values
    return {"results": report, "elapsed_s": time.monotonic() - start, **stats()}


def known_settings(true, estimate):
    """Effective controls add recorder and chair values before comparison."""

    def gains(profile, name):
        adjustments = {v.chair: (v.gain_db, v.color_db) for v in profile.chairs}
        return np.array([profile.level_db, profile.color_db]) + adjustments.get(name, (0.0, 0.0))

    error = np.array([gains(estimate, c.chair) - gains(true, c.chair) for c in true.chairs])
    return {
        "gain_mae_db": float(abs(error[:, 0]).mean()),
        "color_mae_db": float(abs(error[:, 1]).mean()),
        "seating": true.room.seating == estimate.room.seating,
        "decay_error_s": estimate.room.rt60_mid_s - true.room.rt60_mid_s,
        "wet_error": estimate.room.wet - true.room.wet,
    }


def dry_comparison(files, profiles, truth):
    """Apply the latent coefficients to another score's nominal dry synthesis.

    Both sides use identical phases in this test, even when the calibration
    recording was phase rotated. It isolates the transferable filter error.
    """
    report = {}
    for song in HELD:
        take = dry(Score.load(files / "scores" / (song + ".json")), config())
        report[song] = {}
        for case in ("A", "B", "phase"):
            source = Profile.from_dict(truth["A" if case == "phase" else case])
            desired = monaural(take, source)
            denominator = sum(np.sum(x * x, dtype=np.float64) for x in desired.values())
            report[song][case] = {}
            for arm in (
                "joint",
                "level",
                "signed",
                "fixed",
                "spectral",
                "sham",
                "recorder",
                "wrong_chairs",
                "shuffled",
            ):
                candidate = Profile.from_dict(profiles[case][arm])
                z = monaural(take, candidate)
                error = sum(np.sum((y - z[k]) ** 2, dtype=np.float64) for k, y in desired.items())
                report[song][case][arm] = error / denominator
    return report


def run(material, predictions, prediction_seal, dest, workers):
    outputs = verified(predictions, prediction_seal)
    spec = json.loads((predictions / "freeze.json").read_text())
    target_files = verified(material, spec["settings"]["material"])
    folder = predictions / "files"
    profiles = json.loads((folder / "profiles.json").read_text())
    job_settings = {"predictions": prediction_seal, "workers": workers, "songs": list(HELD)}
    run = freeze(
        dest,
        [
            predictions / "seal.json",
            material / "seal.json",
            *map(Path, outputs),
            *map(Path, target_files),
        ],
        ["report.json"],
        scripts=["fit", "predict", "grade"],
        settings=job_settings,
    )
    jobs = [
        (folder, material / "files", k, song, list(profiles[k])) for song in HELD for k in CASES
    ]
    scores = {song: {} for song in HELD}
    with ProcessPoolExecutor(workers) as pool:
        for (_, _, case, song, _), report in zip(jobs, pool.map(compare, jobs), strict=True):
            scores[song][case] = report
            print(
                song,
                case,
                {k: round(v["hybrid"], 5) for k, v in report["results"].items()},
                flush=True,
            )
    truth = json.loads((material / "files/sources.json").read_text())
    errors = {}
    for case in ("A", "B", "phase"):
        source = Profile.from_dict(truth["A" if case == "phase" else case])
        errors[case] = {
            k: known_settings(source, Profile.from_dict(p)) for k, p in profiles[case].items()
        }
    report = {
        "scores": scores,
        "parameters": errors,
        "dry_nmse": dry_comparison(material / "files", profiles, truth),
    }
    dump(dest / "files/report.json", report)
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction_seal")
    parser.add_argument("--material", type=Path, default=ROOT / "material")
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions")
    parser.add_argument("--dest", type=Path, default=OUT / "synthetic")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    run(args.material, args.predictions, args.prediction_seal, args.dest, args.workers)
