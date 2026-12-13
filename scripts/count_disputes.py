"""Mark clock disagreements between the two complete observed concert drafts."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.bridge.sync import synchronize
from experiments.count_disputes import Pages, compare
from experiments.performances.warp import audio, spectrum
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.engraving import score_hash
from symphony.score import Score

from .duet_data import dump
from .festival_book import inputs
from .gatescore_predict import checked, signed

DUPAGE = Path("benchmarks/symphony-editions.json")
FESTIVAL = Path("benchmarks/festival-edition.json")


def study():
    left = json.loads(DUPAGE.read_bytes())
    right = json.loads(FESTIVAL.read_bytes())
    items = list(zip(left["series"], right["items"], strict=True))
    if len(items) != 5:
        raise ValueError("Two complete concerts are required")
    for n, (a, b) in enumerate(items, 1):
        if n != a["movement"] or n != b["movement"]:
            raise ValueError("Unexpected order")
        ledger = (
            Path("outputs/symphony")
            / a["directory"]
            / "predictions"
            / a["audio"]
            / left["candidate"]
            / "ledger.json"
        )
        second = Path("outputs/festival/selection") / str(n)
        other = checked(signed(second, b["selection"]), second / "full/ledger.json")
        wav = Path("data/mahler") / f"{n}.mp3"
        partner = {
            2: Path("runs/concert/andante/performance.wav"),
            4: Path("runs/aria/concert/performance.wav"),
        }.get(n, Path("runs/festival/first") / str(n) / "performance.wav")
        _, base, _, _ = inputs(n)
        key = json.loads((base / "freeze.json").read_bytes())["settings"]["audio"]
        if (
            file_sha256(ledger) != a["ledger"]
            or file_sha256(other) != b["ledger"]
            or file_sha256(wav) != a["audio"]
            or file_sha256(partner) != key
            or a["audio"] == key
        ):
            raise ValueError("Different score or performance")
        yield n, wav, partner, ledger, other


def process(item):
    dest, n, wav, partner, ledger, other = item
    path, stats = synchronize(spectrum(audio(wav))[0], spectrum(audio(partner))[0])
    with (dest / f"{n}.npz").open("xb") as f:
        np.savez_compressed(f, **vars(path))
    scores = [Score.load(p) for p in (ledger, other)]
    timelines = [Pages.from_score(v) for v in scores]
    result = compare(*timelines, path)
    result["alignment"] = stats
    result["ledgers"] = [score_hash(v) for v in scores]
    result["bars"] = [len(s.bars) for s in scores]
    dump(dest / f"{n}.json", result)
    return (
        n,
        result["bars"],
        len(result["stable"]),
        len(result["changes"]),
        round(result["coverage"], 3),
    )


def run(out, workers):
    jobs = list(study())
    files = [
        Path(__file__),
        DUPAGE,
        FESTIVAL,
        "scripts/festival_book.py",
        "scripts/gatescore_predict.py",
        "scripts/duet_data.py",
        "experiments/bridge/sync.py",
        "experiments/count_disputes.py",
        "experiments/performances/warp.py",
        "symphony/score.py",
        "orchestra/parts.py",
        *(path for row in jobs for path in row[1:]),
    ]
    lock = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=[out / f"{i}.{ending}" for i, *_ in jobs for ending in ("json", "npz")],
        settings={
            "stage": "development",
            "notes": "no reference, no edits, DuPage minus Amsterdam",
            "window": 6,
            "coverage": 0.5,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        for report in pool.map(process, [(out, *job) for job in jobs]):
            print(*report, flush=True)
    seal = lock.seal()
    verify_run(Path.cwd(), out, seal)
    print("Comparison seal", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    a = p.parse_args()
    run(a.out, a.workers)
