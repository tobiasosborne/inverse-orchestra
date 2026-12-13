"""Re-read whole-movement submissions against the existing partial Andante audit.

Only this evaluation stage has access to the private sample and MIDI proxy.
Their roles are separate. No clock alignment, scale search or substitution of
a secondary reading is permitted.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import Score

from .andante_audit import midi_as_quarters
from .andante_audit_compare import (
    drift_report,
    frame_report,
    onset_report,
    prediction_notes,
    ref_boundaries,
)
from .duet_data import dump
from .mahler_reference_grade import project_reference, read_musicxml, score
from .mahler_reference_mapping import section_mapping

AUDIT = Path("runs/andante-audit")
SAMPLE = AUDIT / "reference-expanded.json"
MAP = AUDIT / "joint-section-map.json"
PROXY = AUDIT / "proxy-prepared.json"
GRADING = {
    SAMPLE: "b281a587479297fe68b39b443276714eb0a7699d76344d900850394bd294bda0",
    MAP: "816b1c2ba7af353f23a06fd0c5537c98e57b72a279b6c9ab14d4286d2e9ef734",
    PROXY: "a64252701463a3618a9b8860204682b3fe9d21cf8a3e54bfddba406e074b83d4",
}
TOOLS = tuple(
    Path("scripts") / (s + ".py")
    for s in (
        "andante_audit",
        "andante_audit_compare",
        "mahler_reference_grade",
        "mahler_reference_mapping",
        "duet_data",
        "andante_reading_grade",
    )
)


def identities(chairs, sections):
    """Match numbered desks literally. A single named line belongs to desk one."""
    exact, projected = {}, {}
    for c in chairs:
        if c.label in sections:
            exact[c.code] = c.label
        elif c.desk == 1 and c.part.name in sections:
            exact[c.code] = c.part.name
        if c.part.name in sections.values():
            projected[c.code] = c.part.name
    if len(set(exact.values())) != len(exact):
        raise ValueError("Ambiguous desk mapping")
    return exact, projected


def compare(xml, ledger):
    source = json.loads(SAMPLE.read_bytes())
    sections = json.loads(MAP.read_bytes())["reference_section_map"]
    strict, projected = identities(ledger.chairs, sections)
    if section_mapping(xml, sections)["prediction_part_map"] != projected:
        raise ValueError("Section identity differs between score and MusicXML")
    report = {
        "mapped_parts": strict,
        "mapped_sections": projected,
        "unmapped_parts": [c.code for c in ledger.chairs if c.code not in strict],
        "unmapped_sections": [c.code for c in ledger.chairs if c.code not in projected],
    }
    for name, mapping, reference in (
        ("desk", strict, source),
        ("section", projected, project_reference(source, sections)),
    ):
        events, meters = read_musicxml(xml, mapping)
        result = score(events, meters, reference)
        result["outside_cells"] = len(events) - result["exact_written"]["predicted"]
        report[name] = result
    return report


def proxy(xml):
    reference = json.loads(PROXY.read_bytes())
    grid = reference["grid"]
    pred, bounds, _, _ = prediction_notes(xml)
    ref = midi_as_quarters(reference["events"], grid, min_ticks=5)
    ends = ref_boundaries(grid)
    return {
        "coverage": "approximate MIDI realization, not a print reference",
        "onsets": onset_report(pred, ref),
        "frames": frame_report(pred, ref, max(bounds[-1], ends[-1])),
        "drift": drift_report(bounds, ends, Fraction(1)),
        "duration_floor_midi_ticks": 5,
        "tolerance_quarters": "1/12",
    }


def submission(folder, name, audio, files):
    path = folder / "predictions" / name
    attempt = path / "attempt.json"
    if str(attempt) not in files:
        raise ValueError("Missing sealed attempt record")
    record = json.loads(attempt.read_bytes())
    if record.get("method") != name or record.get("audio") != audio:
        raise ValueError("Wrong audio or arm")
    if record.get("failure"):
        return [attempt]
    paths = [path / "concert.musicxml", path / "ledger.json"]
    for p in paths:
        if str(p) not in files or files[str(p)] != record["digests"][p.name]:
            raise ValueError("Unsealed edition")
    return [attempt, *paths]


def assess(record):
    name, paths = record
    attempt = json.loads(paths[0].read_bytes())
    if attempt.get("failure"):
        return name, {"failure": attempt["failure"], "desk_f1": 0.0}
    xml, ledger = paths[1:]
    saved = Score.load(ledger)
    if attempt["chair_map"] != {c.code: asdict(c) for c in saved.chairs} or attempt[
        "written"
    ] != len(saved.notes):
        raise ValueError("Edition and acoustic ledger disagree")
    print_grade = compare(xml, saved)
    return name, {
        "desk_f1": print_grade["desk"]["exact_written"]["f1"],
        "sample": print_grade,
        "proxy": proxy(xml),
        "bars": len(saved.bars),
        "notes": len(saved.notes),
        "unwritten": len(saved.attacks) - len(saved.notes),
        "first_meter": list(saved.bars[0].meter),
        "sha256": file_sha256(xml),
    }


def run(folder, seal, out, workers):
    folder = folder.resolve().relative_to(Path.cwd())
    files = verify_run(Path.cwd(), folder, seal)
    declaration = folder / "freeze.json"
    settings = json.loads(declaration.read_bytes())["settings"]
    primary = settings["primary"]
    readings = {
        name: submission(folder, name, settings["audio"], files) for name in settings["readings"]
    }
    if primary not in readings or not readings:
        raise ValueError("Missing primary reading")
    for p, digest in GRADING.items():
        if file_sha256(p) != digest:
            raise ValueError(f"Different Andante audit input {p.name}")
    output = out / "grades.json"
    run = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *TOOLS,
            "symphony/score.py",
            "orchestra/parts.py",
            declaration,
            folder / "seal.json",
            *GRADING,
            *(p for row in readings.values() for p in row),
        ],
        outputs=[output],
        settings={
            "prediction": seal,
            "primary": primary,
            "known_work": True,
            "audio": settings["audio"],
        },
    )
    with ProcessPoolExecutor(workers) as pool:
        grades = dict(pool.map(assess, readings.items()))
    dump(
        output,
        {"primary": primary, "readings": grades, "primary_desk_f1": grades[primary]["desk_f1"]},
    )
    digest = run.seal()
    verify_run(Path.cwd(), out, digest)
    for name, r in grades.items():
        print(name, round(100 * r["desk_f1"], 3), r.get("failure", ""))
    print("Primary", primary, "grade seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    run(args.run, args.seal, args.out, args.workers)
