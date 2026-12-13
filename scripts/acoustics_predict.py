"""Freeze profile playback on two unused scores before any target comparison."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.acoustics import Profile, dry, mix
from experiments.acoustics.controls import rotate_players
from symphony.score import Score

from .acoustics_common import CASES, ROOT, SONGS, config, dump, finish, freeze, stats, verified, wav
from .acoustics_fit import methods

HELD = SONGS[1:]


def profiles(files, case, wrong):
    base = files / case
    choices = {k: Profile.load(base / (k + ".json")) for k in methods()}
    policy = json.loads((base / "joint.trace.json").read_text())
    other = Profile.load(files / wrong / "joint.json")
    joint = choices["joint"]
    room = joint.room
    opposite = "american" if room.seating == "european" else "european"
    return {
        **choices,
        "default": Profile(),
        "level": Profile.from_dict(policy["level_only"]),
        "wrong_room": replace(joint, room=other.room),
        "wrong_chairs": replace(joint, chairs=other.chairs),
        "shuffled": rotate_players(joint),
        "other_seating": replace(joint, room=replace(room, seating=opposite)),
    }


def predict(job):
    files, out, mixes, name = job
    start = time.monotonic()
    score = Score.load(files / "scores" / (name + ".json"))
    take = dry(score, config())
    for case, choices in mixes.items():
        for arm, profile in choices.items():
            wav(out / case / name / (arm + ".wav"), mix(take, profile), take.sample_rate)
    return {
        "elapsed_s": time.monotonic() - start,
        "score_sha256": take.score_sha256,
        "samples": take.samples,
        "chairs": len(score.chairs),
        "players": len(take.stems),
        **stats(),
    }


def run(material, fit, fit_seal, dest):
    checked = verified(fit, fit_seal)
    fit_spec = json.loads((fit / "freeze.json").read_text())
    material_seal = fit_spec["settings"]["material"]
    verified(material, material_seal)
    mixes = {case: profiles(fit / "files", case, "A" if case == "B" else "B") for case in CASES}
    expected = [
        f"{case}/{song}/{arm}.wav" for case in CASES for song in HELD for arm in mixes[case]
    ]
    expected.extend(["profiles.json", "resources.json"])
    inputs = [fit / "seal.json", material / "seal.json", *map(Path, checked)]
    inputs.extend(material / "files/scores" / (k + ".json") for k in HELD)
    run = freeze(
        dest,
        inputs,
        expected,
        scripts=["fit", "predict"],
        settings={
            "training": fit_seal,
            "material": material_seal,
            "config": config().to_dict(),
            "held": list(HELD),
        },
    )
    out = dest / "files"
    dump(
        out / "profiles.json",
        {case: {k: p.as_dict() for k, p in choices.items()} for case, choices in mixes.items()},
    )
    jobs = [(material / "files", out, mixes, name) for name in HELD]
    with ProcessPoolExecutor(len(jobs)) as pool:
        report = dict(zip(HELD, pool.map(predict, jobs), strict=True))
    dump(out / "resources.json", report)
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_seal")
    parser.add_argument("--material", type=Path, default=ROOT / "material")
    parser.add_argument("--fit", type=Path, default=ROOT / "fit")
    parser.add_argument("--dest", type=Path, default=ROOT / "predictions")
    args = parser.parse_args()
    run(args.material, args.fit, args.fit_seal, args.dest)
