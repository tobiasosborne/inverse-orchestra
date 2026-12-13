"""Generate two new anonymous performances after committing the complete decision."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.selfplay.studio import HOME, render
from scripts.selfplay_forecast import DIGEST, FIT_SEAL, MODEL, UNKNOWN
from scripts.selfplay_music import synthesis

PIECE = Path("scripts/visiting_piece.py")
SCORE_CODE = "0417efa5927ba9a586ab95d92c5e3c0fcd398b8028cdd0ad462f55ab6b23fd38"


def verify_publication(revision):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", revision + "^{commit}"], text=True
    ).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], check=True)
    for p in [
        *Path("experiments/selfplay").glob("*.py"),
        *[
            Path("scripts") / ("selfplay_" + k + ".py")
            for k in (
                "music",
                "doubles",
                "observe",
                "observe_doubles",
                "fit",
                "audio",
                "forecast",
                "worker",
                "grade",
            )
        ],
        PIECE,
        Path("benchmarks/selfplay.md"),
        Path("benchmarks/selfplay-decision.md"),
    ]:
        if p.read_bytes() != subprocess.check_output(["git", "show", f"{commit}:{p}"]):
            raise ValueError(f"{p} differs from the pre-prediction commit")
    return commit


def synthesize(dest):
    if file_sha256(PIECE) != SCORE_CODE:
        raise ValueError("The fixed original score changed")
    from scripts.visiting_piece import arrangement, compose

    score, book = compose()
    options = arrangement(score, book)
    options["seed"] = 46071
    with TemporaryDirectory(dir=HOME) as work:
        folder = Path(work)
        keys = render(score, book["duration"], folder, **options)
        if len(set(keys.values())) != 2:
            raise ValueError("Duplicate recordings")
        if dest is not None:
            for room, key in keys.items():
                (folder / (room + ".wav")).rename(dest / (key + ".wav"))
    return keys, score


def acquire(revision, out):
    commit = verify_publication(revision)
    verify_run(Path.cwd(), MODEL, FIT_SEAL)
    if file_sha256(MODEL / "listener.npz") != DIGEST:
        raise ValueError("Different listener")
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            "scripts/selfplay_music.py",
            PIECE,
            "benchmarks/selfplay.md",
            "benchmarks/selfplay-decision.md",
            MODEL / "seal.json",
            *synthesis(),
        ],
        output_dirs=[out / "audio"],
        settings={"code_commit": commit, "performance_seed": 46071},
    )
    (out / "audio").mkdir()
    synthesize(out / "audio")
    seal = frozen.seal()
    verify_run(Path.cwd(), out, seal)
    print("Audio seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision")
    parser.add_argument("--out", type=Path, default=UNKNOWN)
    args = parser.parse_args()
    acquire(args.revision, args.out)
