"""Write the two preserved solo readings with their independent orchestral clocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.sections.views import PRIMARY, Views
from symphony.score import Score
from symphony.solo import VOCAL, replace_singer
from symphony.transcribe import edition

from .clock_reprint import sources, write
from .duet_data import dump

EARLY = Path("outputs/aria/concert")
LATE = Path("outputs/aria/first")
BASE = Path("outputs/symphony/reassigned-v2/4/ledger.json")
TRIALS = {
    "amsterdam": (EARLY, "e9d8b1576ae74805345cab77fab4c3d2952c7a7a09e1d5befb4805c44c1d7263"),
    "dupage": (LATE, "3c04ce496e2104907020d86c016558d155a61caedd7c8d20d652153bd1465c95"),
}


def reading(which):
    root, seal = TRIALS[which]
    entries = verify_run(Path.cwd(), root, seal)
    if root == EARLY:
        base = root / "reading/original/ledger.json"
        audio = Path("runs/aria/concert/performance.wav")
        features = root / "reading/estimates.npz"
        views = Views(directory=root / "evidence", views=(PRIMARY,))
        if str(base) not in entries:
            raise ValueError("Missing orchestral ledger")
    else:
        audio = Path("data/mahler/4.mp3")
        base = BASE
        features = root / "estimates" / (file_sha256(audio) + ".npz")
        views = Views(views=(PRIMARY,))
        if file_sha256(base) != "8b40ad556e841c2efdb3f099089bece6dec57072ec1660fc1a2cfdd1a801a0cd":
            raise ValueError("Changed development reading")
    if str(features) not in entries:
        raise ValueError("Missing vocal reading")
    key = file_sha256(audio)
    evidence = views.path(PRIMARY, key)
    with np.load(features, allow_pickle=False) as data:
        events = data["solo_notes"]
    return (
        Score.load(base),
        events,
        views.load(PRIMARY, key)["env"],
        [base, features, evidence, root / "seal.json", audio],
    )


def publish(which, out, *, clock_dir=None, clock_name=None, clock_seal=None):
    original, events, env, artifacts = reading(which)
    wave = artifacts[-1]
    clock = None
    if clock_dir is not None:
        files = verify_run(Path.cwd(), clock_dir, clock_seal)
        candidate = clock_dir / clock_name
        if str(candidate) not in files:
            raise ValueError("The requested clock was not sealed")
        clock = Clock.from_dict(json.loads(candidate.read_bytes()))
        artifacts.extend([candidate, clock_dir / "seal.json"])
    details = {
        "source": TRIALS[which][1],
        "audio": file_sha256(wave),
        "clock": clock_seal,
        "study": "development",
    }
    job = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *artifacts,
            *sources(),
            Path(__file__),
            "symphony/solo.py",
            "experiments/sections/views.py",
            "experiments/sections/detect.py",
        ],
        outputs=[out / "placement.json", out / "solo/ledger.json", out / "combined/ledger.json"],
        output_dirs=[out / "solo", out / "combined"],
        settings=details,
    )
    if clock is not None:
        original, issues = write(original.attacks, clock)
        details["orchestral_placement"] = issues
    part, combined, log = replace_singer(original, events, env)
    if any(a.part in VOCAL for a in combined.attacks[: log["first_new_index"]]):
        raise ValueError("Original singer is still present")
    if which == "amsterdam" and clock is None:
        for name, value in (("combined", combined), ("solo", part)):
            ledger = EARLY / "reading" / name / "ledger.json"
            if Score.load(ledger) != value:
                raise ValueError("Cannot reproduce first historical reading")
    details["crosswalk"] = log
    details["solo"] = edition(part, out / "solo")
    details["combined"] = edition(combined, out / "combined")
    dump(out / "placement.json", details)
    digest = job.seal()
    verify_run(Path.cwd(), out, digest)
    print(which, len(part.notes), len(combined.notes), len(combined.bars), "seal", digest)
    return digest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("take", choices=tuple(TRIALS))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--clock", nargs=3, metavar=("RUN", "RELATIVE_FILE", "SEAL"))
    a = p.parse_args()
    args = (
        {}
        if not a.clock
        else {"clock_dir": Path(a.clock[0]), "clock_name": a.clock[1], "clock_seal": a.clock[2]}
    )
    publish(a.take, a.out, **args)
