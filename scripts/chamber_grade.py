"""Grade signed chamber attempts only after establishing complete prediction coverage."""

import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from experiments.provenance import begin_run, verify_run
from symphony.chamber import READINGS
from symphony.score import Attack, Chair, Score

from .chamber_data import CATALOGUE, DEVELOPMENT, GRADING, panels, reference_files, roster
from .chamber_metrics import grade_attacks, grade_musicxml, summarize_panel
from .chamber_reference import load_reference
from .chamber_round import DEV, RESULT, TEST, verify
from .duet_data import dump

COMPARE = (
    ("adapted", "shared"),
    ("adapted", "permuted"),
    ("adapted", "other"),
    ("opening", "shared"),
    ("adapted", "opening"),
    ("calibration", "baseline"),
    ("shared", "baseline"),
    ("adapted", "calibration"),
    ("trajectory", "independent"),
    ("lines", "trajectory"),
    ("shared", "lines"),
    ("portfolio", "adapted"),
    ("unisons", "adapted"),
    ("unisons", "old_lengths"),
    ("audio", "audio_native"),
    ("audio", "unisons"),
)


def check_panel(directory, seal, dev):
    """Check audio, roster and arm populations without opening an answer."""
    if not dev:
        panel = Path("benchmarks/chamber-seal.json")
        if (
            directory != RESULT
            or not panel.exists()
            or json.loads(panel.read_text())["seal"] != seal
        ):
            raise ValueError("The test prediction digest must be archived before grading")
    settings = verify(directory, seal, archived=True)
    records = panels()["dev" if dev else "test"]
    expected = {r["files"][0]["sha256"]: list(roster(r)) for r in records}
    if (
        settings["development"] != dev
        or settings["audio"] != sorted(expected)
        or expected != json.loads((DEV if dev else TEST).read_text())
    ):
        raise ValueError("The submitted recordings and the declared roster panel differ")
    return records


def attack(data):
    return Attack(**{**data, "chair": Chair(**data["chair"])})


def readout(job):
    directory, row, root = job
    key = row["files"][0]["sha256"]
    source = directory / "predictions" / key
    ref = load_reference(row, root, shift_controls=True)
    record = json.loads((source / "attempt.json").read_text())
    events = {
        k: tuple(map(attack, v))
        for k, v in json.loads((source / "events.json").read_text()).items()
    }
    report = {
        "reference": ref.diagnostics,
        "failures": dict(record["failures"]),
        "inventories": {},
        "scores": {},
    }
    mid = record.get("seconds", 0.0) / 2
    tail = replace(ref, attacks=tuple(a for a in ref.attacks if a.start >= mid))
    for k in ("audio", "audio_native"):
        target = Counter(roster(row))
        guessed = (
            Counter(record["inventories"][k][0][0]) if k in record["inventories"] else Counter()
        )
        report["inventories"][k] = {
            "exact": guessed == target,
            "correct": sum((guessed & target).values()),
            "assigned": sum(guessed.values()),
            "expected": sum(target.values()),
            "predicted_roster": sorted(guessed.elements()),
        }
    reference_rows = None
    for name in (
        "shared",
        "adapted",
        "other",
        "permuted",
        "opening",
        "portfolio",
        "lines",
        "independent",
    ):
        if name in events:
            rows = tuple((a.source, a.start, a.end, a.pitch) for a in events[name])
            if reference_rows is not None and reference_rows != rows:
                raise ValueError("Roster comparison changed the acoustic candidates")
            reference_rows = rows
    for name, choice in READINGS.items():
        heard = events.get(choice.assignment, ())
        metadata = record["scores"][name]
        acoustic = grade_attacks(heard, ref)
        late = grade_attacks(tuple(a for a in heard if a.start >= mid), tail)
        acoustic["late_section100"] = late["section100"]
        if "failure" in metadata:
            report["failures"][name] = metadata["failure"]
            score = grade_musicxml(None, ref)
        else:
            ledger = Score.load(source / name / "ledger.json")
            if ledger.attacks != heard:
                raise ValueError("The written score changed the submitted attack sequence")
            mapping = {c.code: (c.section, c.desk) for c in ledger.chairs}
            score = grade_musicxml(source / name / "concert.musicxml", ref, part_map=mapping)
        report["scores"][name] = acoustic | score
    return row["id"], report


def summarize(records, rows):
    result = {}
    pairs = {}
    for name in READINGS:
        sample = {k: record["scores"][name] for k, record in records.items()}
        result[name] = summarize_panel(sample, rows)
        for method, control in COMPARE:
            if method != name:
                continue
            comparison = {k: r["scores"][control] for k, r in records.items()}
            report = summarize_panel(sample, rows, control=comparison)
            pairs[f"{name}-{control}"] = report["paired_work_differences"]
    return {
        "metrics": result,
        "paired": pairs,
        "exact_rosters": {
            name: sum(r["inventories"][name]["exact"] for r in records.values())
            for name in ("audio", "audio_native")
        },
        "failures": {k: r["failures"] for k, r in records.items() if r["failures"]},
    }


def grade(directory, seal, dest, dev, workers):
    if dest.exists():
        raise FileExistsError("Keep the original grade")
    rows = check_panel(directory, seal, dev)
    root = DEVELOPMENT if dev else GRADING
    with ThreadPoolExecutor(max_workers=4) as pool:
        material = list(pool.map(lambda row: reference_files(row, root, acquire=not dev), rows))
    files = [f for batch in material for f in batch]
    inputs = [
        *files,
        directory / "freeze.json",
        directory / "seal.json",
        CATALOGUE,
        Path(__file__),
        "scripts/chamber_metrics.py",
        "scripts/chamber_reference.py",
        "scripts/chamber_data.py",
        "scripts/beethoven_grade.py",
        "scripts/chamber_round.py",
        "symphony/chamber.py",
        "symphony/score.py",
    ]
    cards = dest / "recordings.json"
    out = dest / "summary.json"
    gate = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=[out, cards],
        settings={
            "prediction": seal,
            "development": dev,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        reports = dict(pool.map(readout, [(directory, row, root) for row in rows]))
    dump(cards, reports)
    result = summarize(reports, rows)
    dump(out, result)
    check_panel(directory, seal, dev)
    grade_seal = gate.seal()
    verify_run(Path.cwd(), dest, grade_seal)
    for k, v in result["metrics"].items():
        keys = (
            "section100",
            "section50",
            "desk100",
            "pitch100",
            "elapsed_section_span",
            "nominal_absolute_section_onset",
            "nominal_absolute_section_span",
        )
        print(
            k, *(round(100 * (v["work_balanced"][metric]["mean_f1"] or 0.0), 2) for metric in keys)
        )
    print("Roster", result["exact_rosters"], "Failures", result["failures"])
    print("Grade seal", grade_seal)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("seal")
    p.add_argument("output", type=Path)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    args = p.parse_args()
    grade(args.predictions, args.seal, args.output, args.dev, args.workers)
