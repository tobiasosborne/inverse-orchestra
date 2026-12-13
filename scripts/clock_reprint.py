"""Publish a second clock without changing an attack, its duration, pitch or chair."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from experiments.chamber.length import interpret
from experiments.conductor import Clock
from experiments.provenance import begin_run, file_sha256, manifest_digest, verify_run
from experiments.values import revise
from symphony.movement import revalue
from symphony.placement import place
from symphony.score import Score
from symphony.transcribe import edition

from .duet_data import dump


def write(events, clock):
    """Same notation as the primary movement reader, with the original desks."""
    score, detail = place(events, clock, keep_desks=True, separate_releases=True)
    score = interpret(revise(score, move=False))
    score.validate_evidence(detail["tolerance_seconds"])
    if score.attacks != events:
        raise ValueError("A change of clock may not change acoustic events")
    return score, detail


def sources():
    base = [
        "scripts/clock_reprint.py",
        "scripts/duet_data.py",
        "symphony/score.py",
        "symphony/quantize.py",
        "symphony/placement.py",
        "symphony/desks.py",
        "symphony/transcribe.py",
        "symphony/movement.py",
        "experiments/chamber/length.py",
        "experiments/conductor/clock.py",
        "orchestra/parts.py",
        "orchestra/notation.py",
    ]
    return [
        *base,
        *(
            p
            for folder in ("symphony/engraving", "symphony/expression", "experiments/values")
            for p in Path(folder).glob("*.py")
        ),
    ]


def reprint(ledger, clock_run, seal, key, out, *, variants=False):
    members = verify_run(Path.cwd(), clock_run, seal)
    root = clock_run / key
    files = [root / "clock.json", root / "report.json"]
    if any(str(p) not in members for p in files):
        raise ValueError("Unsealed correction")
    report = json.loads(files[1].read_bytes())
    manifest = ledger.parent / "attempt.json"
    card = json.loads(manifest.read_bytes())
    if card["digests"]["ledger.json"] != file_sha256(ledger):
        raise ValueError("Original movement receipt differs from the ledger")
    original = Score.load(ledger)
    attacks = original.attacks
    signature = manifest_digest({"attacks": [asdict(a) for a in attacks]})
    if report["attacks_sha256"] != signature or report["clock_sha256"] != file_sha256(files[0]):
        raise ValueError("Clock and score refer to different events")
    raw = Clock.from_dict(json.loads(files[0].read_bytes()))
    methods = {"repaired": "original"}
    if variants:
        methods["shorter"] = "shorter"
    destinations = {
        name: out / "predictions" / name if variants else out / "edition" for name in methods
    }
    stamp = begin_run(
        Path.cwd(),
        out,
        inputs=[ledger, manifest, *files, clock_run / "seal.json", *sources()],
        outputs=[p / "attempt.json" for p in destinations.values()],
        output_dirs=destinations.values(),
        settings={
            "audio": card["audio"],
            "input_kind": "sealed-attack-ledger",
            "clock_seal": seal,
            "readings": methods,
            "primary": "repaired",
        },
    )
    for name, method in methods.items():
        dest = destinations[name]
        dest.mkdir(parents=True)
        try:
            grid = revalue(raw, method)
            score, placements = write(attacks, grid)
            summary = edition(score, dest)
            dump(
                dest / "analysis.json",
                {
                    "clock": grid.as_dict(),
                    "placement": placements,
                    "identical_to_source": score == original,
                },
            )
            print(
                name,
                len(original.bars),
                len(score.bars),
                len(score.notes),
                score == original,
                flush=True,
            )
        except (ValueError, ArithmeticError) as exc:
            summary = {"failure": str(exc)}
            print(name, summary, flush=True)
        dump(dest / "attempt.json", summary | {"method": name, "audio": card["audio"]})
    sig = stamp.seal()
    verify_run(Path.cwd(), out, sig)
    print("Reprint seal", sig)
    return sig


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("clock_run", type=Path)
    p.add_argument("digest")
    p.add_argument("key")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants", action="store_true")
    args = p.parse_args()
    reprint(args.ledger, args.clock_run, args.digest, args.key, args.out, variants=args.variants)
