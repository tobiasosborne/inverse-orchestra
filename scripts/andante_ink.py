"""Issue explicit pitch spellings on the exact same sounding and written spans."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

from experiments.orthography import load, propose, rekey
from experiments.provenance import begin_run, file_sha256, verify_run
from orchestra.parts import PERC
from symphony.engraving.pitch import spell_concert
from symphony.score import Score
from symphony.transcribe import edition

from .clock_reprint import sources
from .duet_data import dump
from .gatescore_predict import checked, signed

ORIGINAL = Path("outputs/phase-grid/repaired")
PINS = Path("benchmarks/andante-phase-repair.json")
MODEL = Path("runs/orthography/model/model.json")
MODEL_PIN = "0fe16d2638207f7ce675073ec3f17192b67ab76e81abbe180c353bc177105a41"
CITIES = ("dupage", "amsterdam")
PRIMARY = "both"
CASES = {
    "unchanged": ("phase-length", "none"),
    "key": ("phase-length", "key"),
    "letters": ("phase-length", "letters"),
    "both": ("phase-length", "both"),
    "original": ("base", "none"),
    "original-both": ("base", "both"),
    "native": ("native", "none"),
    "native-both": ("native-phase", "both"),
    "shorter": ("shorter-phase", "none"),
    "shorter-both": ("shorter-phase", "both"),
    "paired": ("paired", "none"),
    "paired-both": ("paired", "both"),
    "preserved": ("preserved", "none"),
    "preserved-both": ("preserved", "both"),
    "shared-both": ("shared", "both"),
}


def names(score):
    for n, a in score.rows():
        if a.part == PERC:
            yield None
        else:
            bar = score.bars[score.locate(n.start)[0]]
            yield n.spelling or spell_concert(a.pitch, bar.fifths, bar.mode)


def revise(score, method, model):
    if method not in ("none", "key", "letters", "both"):
        raise ValueError("Invalid spelling policy")
    candidate = rekey(score, model) if method in ("key", "both") else score
    if method in ("letters", "both"):
        candidate = candidate.with_spellings(propose(candidate, model))
    if (
        candidate.clock != score.clock
        or candidate.attacks != score.attacks
        or [(b.start, b.stop, b.meter) for b in candidate.bars]
        != [(b.start, b.stop, b.meter) for b in score.bars]
        or [(n.start, n.stop, n.attack, n.detached, n.voice) for n in candidate.notes]
        != [(n.start, n.stop, n.attack, n.detached, n.voice) for n in score.notes]
    ):
        raise ValueError("Spelling altered a timed note, performance or meter")
    return candidate, {
        "changed_spellings": sum(
            a != b for a, b in zip(names(score), names(candidate), strict=True)
        ),
        "changed_keys": sum(
            a.fifths != b.fifths for a, b in zip(score.bars, candidate.bars, strict=True)
        ),
        "old_signature_changes": sum(a.fifths != b.fifths for a, b in pairwise(score.bars)),
        "new_signature_changes": sum(a.fifths != b.fifths for a, b in pairwise(candidate.bars)),
    }


def issue(job):
    ledger, method, key, name, dest = job
    dest.mkdir()
    try:
        version, diagnosis = revise(Score.load(ledger), method, load(MODEL, MODEL_PIN))
        dump(dest / "orthography.json", diagnosis)
        result = edition(version, dest)
        if method == "none" and result["digests"]["ledger.json"] != file_sha256(ledger):
            raise RuntimeError("Legacy source changed on serialization")
    except (ValueError, ArithmeticError) as exc:
        result = {"failure": str(exc)}
    dump(dest / "attempt.json", result | {"method": name, "audio": key})
    return dest.parent.parent.name, name, result.get("written", result.get("failure"))


def run(root, workers):
    pins = json.loads(PINS.read_bytes())
    files = [
        *sources(),
        *Path("experiments/orthography").glob("*.py"),
        Path(__file__),
        "scripts/gatescore_predict.py",
        "benchmarks/andante-spelling.md",
        PINS,
        MODEL,
    ]
    jobs = []
    stamps = []
    for city in CITIES:
        folder = ORIGINAL / city
        valid = signed(folder, pins[city])
        audio = json.loads((folder / "freeze.json").read_bytes())["settings"]["audio"]
        items = {
            field: checked(valid, folder / "predictions" / field / "ledger.json")
            for field, _ in CASES.values()
        }
        out = root / city
        stamp = begin_run(
            Path.cwd(),
            out,
            inputs=[*files, folder / "seal.json", folder / "freeze.json", *items.values()],
            outputs=[out / "predictions" / name / "attempt.json" for name in CASES],
            output_dirs=[out / "predictions"],
            settings={
                "primary": PRIMARY,
                "stage": "development",
                "audio": audio,
                "readings": CASES,
                "previous": pins[city],
                "model": MODEL_PIN,
            },
        )
        stamps.append((out, stamp))
        (out / "predictions").mkdir()
        for name, (field, method) in CASES.items():
            jobs.append((items[field], method, audio, name, out / "predictions" / name))
    with ProcessPoolExecutor(workers) as pool:
        for report in pool.map(issue, jobs):
            print(*report, flush=True)
    for folder, stamp in stamps:
        pin = stamp.seal()
        verify_run(Path.cwd(), folder, pin)
        print(folder, pin, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    args = p.parse_args()
    run(args.out, args.workers)
