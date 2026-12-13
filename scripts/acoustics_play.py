"""Play a fresh written score from a saved studio profile and the instrument bank."""

import argparse
from pathlib import Path

import numpy as np

from experiments.acoustics import Profile, perform
from experiments.acoustics.music import crossing_light
from symphony.performance import score_digest
from symphony.score import Score
from symphony.transcribe import edition

from .acoustics_common import OUT, config, dump, finish, freeze, wav


def replay(profile_path, dest, score_path=None):
    """The input list deliberately contains no recording or training take."""
    inputs = [profile_path, Path("symphony/transcribe.py")]
    inputs.extend(sorted(Path("symphony/engraving").glob("*.py")))
    if score_path is not None:
        inputs.append(score_path)
    run = freeze(
        dest,
        inputs,
        [
            "concert.musicxml",
            "score.mid",
            "ledger.json",
            "notes.csv",
            "playback.wav",
            "report.json",
        ],
        scripts=["play"],
        settings={
            "readback": config().to_dict(),
            "score": "custom" if score_path else "Crossing Light",
        },
    )
    path = dest / "files"
    score = crossing_light() if score_path is None else Score.load(score_path)
    key = score_digest(score)
    y = perform(score, Profile.load(profile_path), config())
    if score_digest(score) != key:
        raise ValueError("Playback changed the score")
    report = edition(score, path)
    wav(path / "playback.wav", y, config().sample_rate)
    report.update(score_sha256=key, frames=len(y), peak=float(np.max(abs(y))))
    dump(path / "report.json", report)
    finish(dest, run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument(
        "--score", type=Path, help="A symphony.score ledger. Defaults to Crossing Light."
    )
    parser.add_argument("--dest", type=Path, default=OUT / "play")
    args = parser.parse_args()
    replay(args.profile, args.dest, args.score)
