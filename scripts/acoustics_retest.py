"""Post-evaluation check of how a different fitting phrase changes the profile."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.acoustics import Profile, dry, measure, mix, monaural
from symphony.score import Score

from .acoustics_common import CASES, OUT, ROOT, config, dump, finish, freeze, verified, wav
from .acoustics_fit import calibrate, methods
from .acoustics_grade import known_settings, load


def repeat(material, predictions, primary, primary_seal, dest):
    """Refit on the waltz after grading. Preserve every primary decision."""
    verified(primary, primary_seal)
    spec = json.loads((primary / "freeze.json").read_text())
    predicted = verified(predictions, spec["settings"]["predictions"])
    inputs = verified(
        material, json.loads((predictions / "freeze.json").read_text())["settings"]["material"]
    )
    folder = material / "files"
    profiles = predictions / "files/profiles.json"
    shared = [
        primary / "seal.json",
        profiles,
        folder / "scores/answers.json",
        *(folder / name / "answers.wav" for name in CASES),
    ]
    pickup = dest / "refit"
    paths = [k + ".json" for k in CASES]
    run = freeze(
        pickup,
        shared,
        paths,
        scripts=["fit", "retest"],
        settings={"primary": primary_seal, "training": "answers", "status": "post-evaluation"},
    )
    take = dry(Score.load(folder / "scores/answers.json"), config())
    for name in CASES:
        ref = load(folder / name / "answers.wav")
        result = calibrate([(take, ref)], methods()["joint"], name, pickup / "files")
        print(name, round(result.final_cost, 5), flush=True)
    refit_seal = finish(pickup, run)
    play = dest / "play"
    expected = [name + ".wav" for name in CASES]
    run = freeze(
        play,
        [*map(Path, verified(pickup, refit_seal)), folder / "scores/crossing-light.json"],
        expected,
        scripts=["retest", "grade"],
        settings={"refit": refit_seal},
    )
    third = dry(Score.load(folder / "scores/crossing-light.json"), config())
    for name in CASES:
        fitted = Profile.load(pickup / "files" / (name + ".json"))
        wav(play / "files" / (name + ".wav"), mix(third, fitted), third.sample_rate)
    play_seal = finish(play, run)
    report = dest / "grade"
    run = freeze(
        report,
        [*map(Path, inputs), *map(Path, predicted), *map(Path, verified(play, play_seal))],
        ["comparison.json"],
        scripts=["fit", "retest", "grade"],
        settings={"playback": play_seal},
    )
    initial = json.loads(profiles.read_text())
    result = {}
    for name in CASES:
        old = Profile.from_dict(initial[name]["joint"])
        new = Profile.load(pickup / "files" / (name + ".json"))
        original = monaural(third, old)
        later = monaural(third, new)
        discrepancy = sum(
            np.sum((v - later[k]) ** 2, dtype=np.float64) for k, v in original.items()
        )
        base = sum(np.sum(v * v, dtype=np.float64) for v in original.values())
        target = load(folder / name / "crossing-light.wav")
        y = load(play / "files" / (name + ".wav"))
        values = measure(target, y, third.sample_rate)
        result[name] = {
            "controls_change": known_settings(old, new),
            "dry_difference_relative_to_first": discrepancy / base,
            "original_seating": old.room.seating,
            "refit_seating": new.room.seating,
            "held": values.as_dict(),
        }
    dump(report / "files/comparison.json", result)
    finish(report, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary_seal")
    parser.add_argument("--material", type=Path, default=ROOT / "material")
    parser.add_argument("--predictions", type=Path, default=ROOT / "predictions")
    parser.add_argument("--primary", type=Path, default=OUT / "synthetic")
    parser.add_argument("--dest", type=Path, default=ROOT / "retest")
    args = parser.parse_args()
    repeat(args.material, args.predictions, args.primary, args.primary_seal, args.dest)
