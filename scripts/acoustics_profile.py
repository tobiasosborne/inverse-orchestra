"""Estimate one portable studio profile on explicit windows of an aligned WAV."""

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.acoustics import Search, dry, fit_many
from symphony.score import Score

from .acoustics_common import OUT, config, dump, finish, freeze


def calibrate(audio, ledger, windows, dest, *, mode="performance", preset="orchestra", chairs=8):
    """Use only the requested fitting windows on the supplied score clock."""
    cfg = replace(config(), mode=mode, preset=preset)
    search = Search(max_chairs=chairs)
    run = freeze(
        dest,
        [audio, ledger],
        ["profile.json", "trace.json"],
        scripts=["profile"],
        settings={"windows": windows, "config": cfg.to_dict(), "max_chairs": chairs},
    )
    score = Score.load(ledger)
    pairs = [(dry(score, cfg, start_s=a, end_s=b), audio) for a, b in windows]
    result = fit_many(pairs, settings=search)
    result.profile.save(dest / "files/profile.json")
    dump(dest / "files/trace.json", result.as_dict())
    finish(dest, run)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("ledger", type=Path)
    parser.add_argument(
        "--window",
        nargs=2,
        type=float,
        metavar=("START_SECONDS", "END_SECONDS"),
        action="append",
        required=True,
    )
    parser.add_argument("--mode", choices=("performance", "readback"), default="performance")
    parser.add_argument(
        "--preset",
        choices=("solo", "chamber", "chamber_orchestra", "orchestra"),
        default="orchestra",
    )
    parser.add_argument("--chairs", type=int, default=8)
    parser.add_argument("--dest", type=Path, default=OUT / "calibration")
    args = parser.parse_args()
    calibrate(
        args.audio,
        args.ledger,
        args.window,
        args.dest,
        mode=args.mode,
        preset=args.preset,
        chairs=args.chairs,
    )
