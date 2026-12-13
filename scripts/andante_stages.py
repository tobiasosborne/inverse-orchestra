"""Decompose a sealed Andante print grade into exact, nested matching tests."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import Score

from .andante_reading_grade import GRADING, MAP, SAMPLE, TOOLS, identities, submission
from .duet_data import dump
from .mahler_reference_grade import read_musicxml, score


def stages(reference, events, meters):
    """Retain the complete pitch multiset. Never optimize a transposition or time offset."""
    standard = score(events, meters, reference)
    cells = {(c["part"], int(c["bar"])): tuple(c["meter"]) for c in reference["coverage"]}
    ref = []
    for e in reference["events"]:
        part = e["part"]
        bar = int(e["bar"])
        ref.append(
            (
                part,
                bar,
                int(e["pitch"]),
                Fraction(e["offset"]),
                cells[part, bar],
                Fraction(e["duration"]),
                (e["step"], int(e["alter"]), int(e["octave"])),
            )
        )
    written = [
        (
            e["part"],
            e["bar"],
            e["pitch"],
            e["offset"],
            meters.get((e["part"], e["bar"])),
            e["duration"],
            e["spelling"],
        )
        for e in events
        if (e["part"], e["bar"]) in cells
    ]

    def group(part):
        x = [v for v in ref if part is None or v[0] == part]
        y = [v for v in written if part is None or v[0] == part]
        counts = {"reference": len(x), "predicted": len(y)}
        for name, index in (
            ("pitch_in_bar", 3),
            ("onset", 4),
            ("meter", 5),
            ("duration", 6),
            ("spelling", 7),
        ):
            counts[name] = (Counter(t[:index] for t in x) & Counter(t[:index] for t in y)).total()

        # Give spelling an independent check, to avoid attributing a joint miss to a length alone.
        def lex(t):
            return (*t[:5], t[-1])

        counts["spelled_onset"] = (Counter(map(lex, x)) & Counter(map(lex, y))).total()
        return counts

    by_part = {name: group(name) for name in sorted({p for p, _ in cells})}
    summary = group(None)
    if any(v != sum(part[k] for part in by_part.values()) for k, v in summary.items()):
        raise ValueError("Counts differ between desk and ensemble")
    if (
        summary["predicted"] != standard["exact_written"]["predicted"]
        or summary["spelling"] != standard["exact_written"]["matched"]
        or summary["onset"] != standard["pitch_onset"]["matched"]
    ):
        raise ValueError("Stage counts diverged from the frozen grading rule")
    return {
        "by_part": by_part,
        "overall": summary,
        "cells": len(cells),
        "bars": len({i for _, i in cells}),
    }


def run(folder, seal, out):
    inputs = verify_run(Path.cwd(), folder, seal)
    spec = folder / "freeze.json"
    settings = json.loads(spec.read_bytes())["settings"]
    panel = {
        name: submission(folder, name, settings["audio"], inputs) for name in settings["readings"]
    }
    for file in (SAMPLE, MAP):
        if file_sha256(file) != GRADING[file]:
            raise ValueError("Different review sample")
    report = out / "counts.json"
    job = begin_run(
        Path.cwd(),
        out,
        inputs=[
            Path(__file__),
            *TOOLS,
            folder / "seal.json",
            spec,
            SAMPLE,
            MAP,
            "symphony/score.py",
            "orchestra/parts.py",
            *(p for v in panel.values() for p in v),
        ],
        outputs=[report],
        settings={"forecast": seal, "stage": "development", "primary": settings["primary"]},
    )
    reference = json.loads(SAMPLE.read_bytes())
    sections = json.loads(MAP.read_bytes())["reference_section_map"]
    results = {}
    for name, paths in panel.items():
        card = json.loads(paths[0].read_bytes())
        if "failure" in card:
            results[name] = {"failure": card["failure"]}
            continue
        ledger = Score.load(paths[2])
        selected, _ = identities(ledger.chairs, sections)
        events, meters = read_musicxml(paths[1], selected)
        result = stages(reference, events, meters)
        result["unmapped"] = sum(a.chair.code not in selected for _, a in ledger.rows())
        result["outside_cells"] = len(events) - result["overall"]["predicted"]
        result["unwritten"] = len(ledger.attacks) - len(ledger.notes)
        if len(ledger.notes) != len(events) + result["unmapped"]:
            raise ValueError("Coverage does not reconcile with the written notes")
        results[name] = result
        print(name, *result["overall"].values(), flush=True)
    dump(report, results)
    signature = job.seal()
    verify_run(Path.cwd(), out, signature)
    print("Stage seal", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.folder, args.seal, args.out)
