"""Issue all frozen solo editions for each concert, then compare the originals."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.provenance import verify_run

from .solo_editions import publish
from .song_clock_blind import ARMS


def edition(job):
    city, folder, clock, file, seal = job
    return publish(city, folder, clock_dir=clock, clock_name=file, clock_seal=seal)


def main(clock, out, workers, *, phrases=False):
    if phrases:
        from .song_clock_phrase_blind import ARMS as arms

        manifest = Path("benchmarks/song-clock-phrases.json")
    else:
        arms = ARMS
        manifest = Path("benchmarks/song-clock.json")
    policy = json.loads(manifest.read_bytes())
    seal = policy["forecast"]
    verify_run(Path.cwd(), clock, seal)
    if arms != (policy["primary"], *policy["controls"]):
        raise ValueError("Song clock panel changed")
    jobs = [
        (city, out / (city + "-" + arm), clock, f"{letter}/{arm}.json", seal)
        for arm in arms
        for city, letter in (("amsterdam", "a"), ("dupage", "b"))
    ]
    if any(folder.exists() for _, folder, *_ in jobs):
        raise FileExistsError("Use a new folder for the panel")
    with ProcessPoolExecutor(workers) as pool:
        digests = list(pool.map(edition, jobs))
    from .solo_print_grade import run

    for (_, folder, *_), digest in zip(jobs, digests, strict=True):
        print(folder, digest, flush=True)
        run(folder, digest, out / (folder.name + "-grade"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clock", type=Path, default=Path("outputs/song-clock/first"))
    p.add_argument("--phrases", action="store_true", help="Compare the six frozen phrase methods")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    a = p.parse_args()
    main(a.clock, a.out, a.workers, phrases=a.phrases)
