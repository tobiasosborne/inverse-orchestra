"""Generate waveforms and event labels only for the teaching and selection scores."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import begin_run, verify_run
from experiments.selfplay.music import TRAIN, jobs, variant
from experiments.selfplay.studio import BANKS, LEARN, events, render


def synthesis():
    return [
        "experiments/selfplay/studio.py",
        *BANKS,
        "orchestra/parts.py",
        "symphony/score.py",
        "experiments/visiting/model.py",
        "experiments/visiting/play.py",
        *[
            path
            for parent in (
                "experiments/library",
                "experiments/colours",
                "experiments/cantabile",
                "symphony/performance",
            )
            for path in Path(parent).glob("*.py")
        ],
    ]


def generate(job):
    dest, name, j = job
    score, cfg = variant(name, j)
    duration = round(score.clock[-1][1] + 3.0, 6)
    with TemporaryDirectory(dir=dest) as folder:
        folder = Path(folder)
        files = render(score, duration, folder, **cfg)
        for key, digest in files.items():
            (folder / f"{key}.wav").rename(dest / "audio" / f"{digest}.wav")
    print(name, j, len(score.notes), flush=True)
    return {
        "work": name,
        "arrangement": j,
        "fit": name in TRAIN,
        "audio": files,
        "labels": events(score),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=LEARN)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=5)
    args = parser.parse_args()
    target = args.out / "examples.json"
    frozen = begin_run(
        Path.cwd(),
        args.out,
        inputs=[
            Path(__file__),
            "experiments/selfplay/music.py",
            "benchmarks/selfplay.md",
            "scripts/library_listen.py",
            "scripts/colours_listen.py",
            "scripts/cantabile_listen.py",
            "experiments/acoustics/music.py",
            *synthesis(),
        ],
        outputs=[target],
        output_dirs=[args.out / "audio"],
    )
    (args.out / "audio").mkdir()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(generate, [(args.out, k, j) for k, j in jobs()]))
    if len(list((args.out / "audio").glob("*.wav"))) != 2 * len(rows):
        raise ValueError("Duplicate takes")
    with target.open("x") as f:
        json.dump(rows, f, sort_keys=True, allow_nan=False)
    seal = frozen.seal()
    verify_run(Path.cwd(), args.out, seal)
    print("Music", seal)


if __name__ == "__main__":
    main()
