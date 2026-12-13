"""Read the preselected print cells against all archived Amsterdam Scherzo attempts."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from experiments.provenance import begin_run, verify_run
from experiments.provenance.history import verify_history
from symphony.score import Chair, Score

from .andante_reading_grade import submission
from .andante_stages import stages
from .duet_data import dump
from .mahler_reference_grade import read_musicxml, score
from .scherzo_print_validate import load_checked, validate

PANEL = Path("benchmarks/festival-receipts.json")
FIRST = Path("outputs/festival/first/3")
SAMPLE = Path("runs/scherzo-print")
FOLLOWUP = Path("outputs/festival/scherzo-revision")
RECEIPT = Path("benchmarks/scherzo-revision-first.json")
# Concert pitches. One line in the selection means the numbered desk,
# never a best match among the voices or a pooled section.
SOURCE = {
    Chair(8, 1): "Violin I",
    Chair(8, 2): "Violin II",
    Chair(10, 1): "Cello",
    Chair(0, 1): "Flute I",
    Chair(3, 1): "Bassoon I",
    Chair(4, 1): "Horn I",
    Chair(6, 1): "Trombone I",
}


def compare(paths, reference):
    result = json.loads(paths[0].read_bytes())
    if "failure" in result:
        return {"failure": result["failure"], "f1": 0.0}
    xml, ledger = paths[1:]
    saved = Score.load(ledger)
    if result["chair_map"] != {c.code: asdict(c) for c in saved.chairs} or result["written"] != len(
        saved.notes
    ):
        raise ValueError("Archived chair map differs from the score")
    mapping = {c.code: SOURCE[c] for c in saved.chairs if c in SOURCE}
    events, meters = read_musicxml(xml, mapping) if mapping else ([], {})
    grade = score(events, meters, reference)
    detail = stages(reference, events, meters)
    unmapped = sum(a.chair not in SOURCE for _, a in saved.rows())
    outside = len(events) - grade["exact_written"]["predicted"]
    if unmapped + outside + grade["exact_written"]["predicted"] != len(saved.notes):
        raise ValueError("Missing or repeated score events")
    return {
        "f1": grade["exact_written"]["f1"],
        "all_written": len(saved.notes),
        "unplaced": len(saved.attacks) - len(saved.notes),
        "bars": len(saved.bars),
        "missing_parts": sorted(set(SOURCE.values()) - set(mapping.values())),
        "unmapped_predictions": unmapped,
        "outside_cells": outside,
        "exact": grade["exact_written"],
        "onset": grade["pitch_onset"],
        "meter_cells": grade["meter_correct_part_bars"],
        "stages": detail,
    }


def forecasts():
    card = json.loads(PANEL.read_bytes())["3"]
    forecast = card["read"]
    files = verify_history(Path.cwd(), FIRST, forecast)
    config = json.loads((FIRST / "freeze.json").read_bytes())["settings"]
    if (
        config["track"] != 3
        or config["primary"] != card["primary"]
        or config["primary"] != "integrated"
        or config["audio"] != card["audio"]
    ):
        raise ValueError("Unexpected Scherzo reader")
    attempts = {
        name: submission(FIRST, name, config["audio"], files) for name in config["readings"]
    }
    record = json.loads(RECEIPT.read_bytes())
    versions = verify_history(Path.cwd(), FOLLOWUP, record["forecast"])
    decision = json.loads((FOLLOWUP / "freeze.json").read_bytes())["settings"]
    if (
        decision["source"] != forecast
        or decision["audio"] != config["audio"]
        or decision["primary"] != record["primary"]
        or decision["primary"] != "shorter-both"
    ):
        raise ValueError("Unexpected revision receipt")
    revisions = {
        name: submission(FOLLOWUP, name, config["audio"], versions) for name in decision["readings"]
    }
    if len(revisions) != record["editions"] or record["control"] not in revisions:
        raise ValueError("Incomplete revision panel")
    return forecast, attempts, record, revisions


def run(sample, selection, out):
    forecast, attempts, record, revisions = forecasts()
    references = SAMPLE / "reference.json"
    manifest = SAMPLE / "selection.json"
    report = out / "grades.json"
    freeze = begin_run(
        Path.cwd(),
        out,
        inputs=[
            PANEL,
            RECEIPT,
            FOLLOWUP / "seal.json",
            FOLLOWUP / "freeze.json",
            "benchmarks/scherzo-revision.md",
            *(p for v in revisions.values() for p in v),
            FIRST / "seal.json",
            FIRST / "freeze.json",
            references,
            manifest,
            Path(__file__),
            "benchmarks/scherzo-print.md",
            "symphony/score.py",
            "orchestra/parts.py",
            *(p for v in attempts.values() for p in v),
            *[
                Path("scripts") / (m + ".py")
                for m in (
                    "scherzo_print_validate",
                    "andante_reading_grade",
                    "andante_stages",
                    "mahler_reference_grade",
                    "duet_data",
                )
            ],
        ],
        outputs=[report],
        settings={
            "source": forecast,
            "revision_forecast": record["forecast"],
            "revision_primary": record["primary"],
            "coverage": selection,
            "reference": sample,
            "mapping": {c.code: v for c, v in SOURCE.items()},
            "primary": "integrated",
        },
    )
    gold = load_checked(references, sample)
    chosen = load_checked(manifest, selection)
    if set(chosen["cells"]) != set(SOURCE.values()):
        raise ValueError("Selection is not the fixed list of desks")
    coverage = validate(gold, chosen)
    if not coverage["covered"] or not coverage["attacks"]:
        raise ValueError("No verifiable source attacks in the fixed windows")
    results = {name: compare(paths, gold) for name, paths in attempts.items()}
    later = {name: compare(paths, gold) for name, paths in revisions.items()}
    for key in ("integrated", "shorter"):
        if results[key] != later[key + "-base"]:
            raise ValueError("Re-export did not reproduce the first grade")
    for name, value in {**results, **later}.items():
        print(
            name, round(100 * value["f1"], 2), value.get("exact", value.get("failure")), flush=True
        )
    dump(
        report,
        {
            "primary": "integrated",
            "forecast": forecast,
            "reference": sample,
            "coverage": coverage,
            "readings": results,
            "development": {
                "primary": record["primary"],
                "control": record["control"],
                "forecast": record["forecast"],
                "readings": later,
            },
        },
    )
    seal = freeze.seal()
    verify_run(Path.cwd(), out, seal)
    print("Print grade", seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample_sha256")
    p.add_argument("selection_sha256")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.sample_sha256, args.selection_sha256, args.out)
