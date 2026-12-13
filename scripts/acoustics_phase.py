"""Repeat the synthetic phase control on independent draws of the same two scores."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.acoustics import Profile, dry, measure, mix
from experiments.acoustics.controls import rotate_phase
from symphony.score import Score

from .acoustics_common import OUT, ROOT, config, dump, finish, freeze, verified, wav
from .acoustics_fit import calibrate, methods
from .acoustics_grade import known_settings, load

# Independent phases within each player. Every pair of seeds is fixed
# before fitting. The transfer passage uses different phases again.
SEEDS = tuple((3811 + 100 * k, 3812 + 100 * k) for k in range(6))
ARMS = ("joint", "fixed", "spectral")
SCRIPTS = ("phase", "fit", "grade")


def targets(material, primary, seal, dest):
    """Reuse the original notes and room. Draw only the carrier rotations."""
    verified(primary, seal)
    files = material / "files"
    truth = files / "sources.json"
    songs = ("calls", "answers")
    scores = [files / "scores" / (name + ".json") for name in songs]
    expected = [f"{j}/{song}.wav" for j in range(len(SEEDS)) for song in songs]
    run = freeze(
        dest,
        [primary / "seal.json", truth, *scores],
        expected,
        scripts=SCRIPTS,
        settings={"previous": seal, "phase_seeds": SEEDS, "config": config().to_dict()},
    )
    studio = Profile.from_dict(json.loads(truth.read_text())["A"])
    for k, path in enumerate(scores):
        take = dry(Score.load(path), config())
        for j, seed in enumerate(SEEDS):
            rotated = rotate_phase(take, seed[k])
            wav(
                dest / "files" / str(j) / (songs[k] + ".wav"),
                mix(rotated, studio),
                take.sample_rate,
            )
    return finish(dest, run)


def estimate(job):
    files, material, folder, index = job
    take = dry(Score.load(material / "files/scores/calls.json"), config())
    y = load(files / str(index) / "calls.wav")
    for arm in ARMS:
        report = calibrate([(take, y)], methods()[arm], arm, folder / str(index))
        print(
            "fit",
            index,
            arm,
            round(report.signed_weight, 4),
            round(report.final_cost, 5),
            flush=True,
        )


def train(material, targets_dir, target_seal, dest, workers):
    verified(targets_dir, target_seal)
    inputs = [targets_dir / "seal.json", material / "files/scores/calls.json"]
    inputs.extend(targets_dir / "files" / str(j) / "calls.wav" for j in range(len(SEEDS)))
    expected = [f"{j}/{k}.json" for j in range(len(SEEDS)) for k in ARMS]
    run = freeze(
        dest,
        inputs,
        expected,
        scripts=SCRIPTS,
        settings={"targets": target_seal, "workers": workers, "methods": list(ARMS)},
    )
    jobs = [(targets_dir / "files", material, dest / "files", j) for j in range(len(SEEDS))]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(estimate, jobs))
    return finish(dest, run)


def predict(material, trained, fit_seal, dest):
    inputs = verified(trained, fit_seal)
    score = material / "files/scores/answers.json"
    expected = [f"{j}/{k}.wav" for j in range(len(SEEDS)) for k in ARMS]
    run = freeze(
        dest, [score, *map(Path, inputs)], expected, scripts=SCRIPTS, settings={"fits": fit_seal}
    )
    take = dry(Score.load(score), config())
    for j in range(len(SEEDS)):
        for arm in ARMS:
            profile = Profile.load(trained / "files" / str(j) / (arm + ".json"))
            wav(dest / "files" / str(j) / (arm + ".wav"), mix(take, profile), take.sample_rate)
    return finish(dest, run)


def grade(material, targets_dir, target_seal, trained, fit_seal, predicted, seal, dest):
    info = material / "files/sources.json"
    inputs = [info]
    for folder, digest in ((targets_dir, target_seal), (trained, fit_seal), (predicted, seal)):
        inputs.extend(map(Path, verified(folder, digest)))
    run = freeze(dest, inputs, ["report.json"], scripts=SCRIPTS, settings={"predictions": seal})
    source = Profile.from_dict(json.loads(info.read_text())["A"])
    results = []
    for j in range(len(SEEDS)):
        target = load(targets_dir / "files" / str(j) / "answers.wav")
        row = {}
        for arm in ARMS:
            estimate = Profile.load(trained / "files" / str(j) / (arm + ".json"))
            y = load(predicted / "files" / str(j) / (arm + ".wav"))
            row[arm] = {
                **known_settings(source, estimate),
                **measure(target, y, config().sample_rate).as_dict(),
            }
        results.append(row)
    dump(dest / "files/report.json", {"phase_seeds": SEEDS, "trials": results})
    finish(dest, run)


def study(material, primary, seal, root, workers):
    cases, fitted, pred = (root / k for k in ("targets", "fit", "play"))
    first = targets(material, primary, seal, cases)
    second = train(material, cases, first, fitted, workers)
    saved = predict(material, fitted, second, pred)
    grade(material, cases, first, fitted, second, pred, saved, root / "grade")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary_seal")
    parser.add_argument("--primary", type=Path, default=OUT / "synthetic")
    parser.add_argument("--material", type=Path, default=ROOT / "material")
    parser.add_argument("--dest", type=Path, default=ROOT / "rotations")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    study(args.material, args.primary, args.primary_seal, args.dest, args.workers)
