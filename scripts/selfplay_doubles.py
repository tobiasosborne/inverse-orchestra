"""Add denser arrangements of the four original teaching pieces after development."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import begin_run, verify_run
from experiments.selfplay.doubles import STUDIES, double
from experiments.selfplay.studio import HOME, events, render
from scripts.selfplay_music import synthesis

EXTRA = HOME / "double"


def generate(job):
    dest, name, j = job
    score, cfg = double(name, j)
    with TemporaryDirectory(dir=dest) as folder:
        folder = Path(folder)
        files = render(score, round(score.clock[-1][1] + 3.0, 6), folder, **cfg)
        for key, digest in files.items():
            (folder / f"{key}.wav").rename(dest / "audio" / f"{digest}.wav")
    print(name, j, len(score.notes), flush=True)
    return {"work": name, "arrangement": j, "fit": True, "audio": files, "labels": events(score)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=EXTRA)
    a = p.parse_args()
    target = a.out / "examples.json"
    frozen = begin_run(
        Path.cwd(),
        a.out,
        inputs=[
            Path(__file__),
            "experiments/selfplay/music.py",
            "experiments/selfplay/doubles.py",
            "benchmarks/selfplay.md",
            "scripts/library_listen.py",
            "scripts/colours_listen.py",
            "scripts/cantabile_listen.py",
            "experiments/acoustics/music.py",
            "scripts/selfplay_music.py",
            *synthesis(),
        ],
        outputs=[target],
        output_dirs=[a.out / "audio"],
    )
    (a.out / "audio").mkdir()
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(generate, [(a.out, k, j) for k, j in STUDIES]))
    with target.open("x") as f:
        json.dump(rows, f, sort_keys=True, allow_nan=False)
    seal = frozen.seal()
    verify_run(Path.cwd(), a.out, seal)
    print("Additional teaching", seal)
