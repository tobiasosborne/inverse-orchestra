"""Conditional decay sensitivity with fitted gains, colors, sends and seating fixed."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.acoustics import Profile, dry, mix
from experiments.acoustics.loss import Criterion, read_audio
from symphony.score import Score

from .acoustics_common import CASES, OUT, ROOT, config, dump, finish, freeze, verified, wav
from .acoustics_recording import CONCERT, REAL, TEST, performance

DECAYS = (0.60, 1.03, 1.75, 2.56, 3.00, 3.56, 4.20, 5.00)
SOURCES = ["recording", "decay"]


def vary(profile, rt):
    return replace(
        profile,
        room=replace(
            profile.room, rt60_low_s=rt * 2.05 / 1.75, rt60_mid_s=rt, rt60_high_s=rt * 1.15 / 1.75
        ),
    )


def study(root, synthetic, recording):
    prev = OUT / "synthetic"
    field = OUT / "recording"
    verified(prev, synthetic)
    verified(field, recording)
    scores = {
        "concert": REAL / "files/concert/score.json",
        "answers": ROOT / "material/files/scores/answers.json",
    }
    inputs = [prev / "seal.json", field / "seal.json", *scores.values()]
    profiles = {case: ROOT / "fit/files" / case / "joint.json" for case in CASES}
    profiles["concert"] = ROOT / "recording-fit/files/concert/joint.json"
    cases = [(k, 0) for k in CASES] + [("concert", j) for j in range(len(TEST))]
    paths = [f"{name}/{j}-{k}.wav" for name, j in cases for k in range(len(DECAYS))]
    play = root / "play"
    run = freeze(
        play,
        [*inputs, *profiles.values()],
        paths,
        scripts=SOURCES,
        settings={
            "observed": [synthetic, recording],
            "status": "post-evaluation sensitivity",
            "rt60_mid": list(DECAYS),
            "intervals": TEST,
        },
    )
    waltz = dry(Score.load(scores["answers"]), config())
    concert = Score.load(scores["concert"])
    for name, j in cases:
        take = waltz
        if name == "concert":
            a, b = TEST[j]
            take = dry(concert, performance(), start_s=a, end_s=b)
        p = Profile.load(profiles[name])
        for k, rt in enumerate(DECAYS):
            wav(play / "files" / name / f"{j}-{k}.wav", mix(take, vary(p, rt)), take.sample_rate)
        print(name, j, flush=True)
    seal = finish(play, run)

    targets = {case: ROOT / "material/files" / case / "answers.wav" for case in CASES}
    grade = root / "grade"
    run = freeze(
        grade,
        [*map(Path, verified(play, seal)), *targets.values(), CONCERT],
        ["curves.json"],
        scripts=SOURCES,
        settings={"predictions": seal},
    )
    sr = config().sample_rate
    report = {k: [] for k in profiles}
    for name, j in cases:
        if name == "concert":
            a, b = TEST[j]
            y = read_audio(CONCERT, sr, round(a * sr), round((b - a) * sr))
        else:
            y, rate = sf.read(targets[name], dtype="float32", always_2d=True)
            if rate != sr:
                raise ValueError("Unexpected target sample rate")
        measure = Criterion(y, sr)
        rows = []
        for k, rt in enumerate(DECAYS):
            z, rate = sf.read(
                play / "files" / name / f"{j}-{k}.wav", dtype="float32", always_2d=True
            )
            if rate != sr:
                raise ValueError("Unexpected playback rate")
            rows.append(measure.measure(z).as_dict())
        report[name].append(rows)
    for k, data in report.items():
        print(k, np.round(np.mean([[r["hybrid"] for r in v] for v in data], axis=0), 6))
    dump(grade / "files/curves.json", {"rt60_mid": DECAYS, "data": report})
    finish(grade, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synthetic_seal")
    parser.add_argument("recording_seal")
    parser.add_argument("--dest", type=Path, default=ROOT / "decay")
    args = parser.parse_args()
    study(args.dest, args.synthetic_seal, args.recording_seal)
