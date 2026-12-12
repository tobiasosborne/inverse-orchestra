"""Engrave and round-trip the frozen historical variants before grading their written scores."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import mido
import numpy as np

from experiments.provenance import begin_run, verify_run
from orchestra import export
from orchestra.corpus import material
from orchestra.evidence import decode_events
from orchestra.notation import arrange
from orchestra.parts import PARTS, PERC
from orchestra.pulse import Q, make_grid
from scripts.beethoven_grade import grade_written, load_reference, read_musicxml, tally
from scripts.resonance_data import ROOT

VARIANTS = ("original", "control", "fusion_shared")
METRICS = ("section_local", "section_absolute", "desk_absolute", "multi_desk_absolute", "bar_grid")


def check_midi(score, path):
    grid = score.grid
    factor = 160 // grid.unit
    delay = max(0, round(grid.times[0] * 960))
    expected = Counter(
        (PARTS[k].name, n.pitch, delay + factor * t, action)
        for k, c, n in score.rows()
        for action, t in (("note_on", c.a), ("note_off", c.b))
    )
    actual = Counter()
    for track in mido.MidiFile(path).tracks:
        t = 0
        for message in track:
            t += message.time
            if message.type in ("note_on", "note_off"):
                actual[track.name, message.note, t, message.type] += 1
    if actual != expected:
        raise ValueError(f"MIDI changed the note ledger in {path}")


def check_xml(score, path):
    g = score.grid
    predicted = read_musicxml(path, {f"P{k}": (k, None) for k in score.parts})
    expected = Counter()
    divisor = Q * g.unit // 4
    for k, c, n in score.rows():
        if k == PERC:
            continue
        bar = int(np.searchsorted(g.bars, c.a, side="right") - 1)
        meter = (int((g.bars[bar + 1] - g.bars[bar]) // Q), g.unit)
        pos = Fraction(int(c.a - g.bars[bar]), divisor)
        expected[bar, pos, Fraction(int(c.b - c.a), divisor), k, n.pitch, meter] += 1
    actual = Counter(
        (n.bar, n.position, n.duration, n.section, n.pitch, n.meter) for n in predicted.notes
    )
    if actual != expected:
        raise ValueError(f"MusicXML changed the note ledger in {path}")


def render(job):
    path, original, folder = job
    with np.load(path) as a, np.load(original / path.name) as z:
        d = {k: a[k] for k in ("meta", "beat", "env", "repair", "drum")}
        for variant in VARIANTS:
            post = np.column_stack([z[variant], z["other"]])
            events = decode_events(d, z["real"], post, threshold=0.36, double=0.44)
            score = arrange(events, make_grid(d["beat"], events), d["env"])
            xml = folder / variant / (path.stem + ".musicxml")
            export.xml(score, xml, "Section evidence", "Audio", "")
            export.midi(score, xml.with_suffix(".mid"))
            check_xml(score, xml)
            check_midi(score, xml.with_suffix(".mid"))
    return path.name


def pooled(records):
    return {
        k: tally(
            *(sum(row[k][s] for row in records) for s in ("correct", "predicted", "reference"))
        )
        for k in METRICS
    }


def grade(run, seal, paths):
    verify_run(Path.cwd(), run, seal)
    refs = {p.stem[:7]: load_reference(p.stem[:7]) for p in paths[::4]}
    result = {"seal": seal, "all": {}, "passages": {}}
    for variant in VARIANTS:
        rows = []
        for path in paths:
            xml = run / variant / (path.stem + ".musicxml")
            parts = read_musicxml(xml).parts
            first = read_musicxml(xml, {p: (int(p[1:]), None) for p in parts})
            rows.append(grade_written(first, refs[path.stem[:7]]))
        result["all"][variant] = pooled(rows)
        result["passages"][variant] = {
            paths[i].stem[:7]: pooled(rows[i : i + 4]) for i in range(0, len(paths), 4)
        }
    with (run / "grade.json").open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print(result["all"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("original_seal")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "written")
    args = parser.parse_args()
    verify_run(Path.cwd(), args.original, args.original_seal)
    old = json.loads((args.original / "freeze.json").read_text())
    if old["settings"]["split"] != "test":
        raise ValueError("This diagnostic requires the historical panel")
    paths = material("test")
    inputs = [
        args.original / "seal.json",
        *old["outputs"],
        *paths,
        Path(__file__),
        "scripts/beethoven_grade.py",
        "benchmarks/resonance-transfer.md",
        *Path("orchestra").glob("*.py"),
    ]
    output = [
        args.output / k / (p.stem + ext)
        for k in VARIANTS
        for p in paths
        for ext in (".musicxml", ".mid")
    ]
    frozen = begin_run(
        Path.cwd(),
        args.output,
        inputs=inputs,
        outputs=output,
        settings={"source": args.original_seal, "variants": VARIANTS},
    )
    for k in VARIANTS:
        (args.output / k).mkdir()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, name in enumerate(
            pool.map(render, ((p, args.original, args.output) for p in paths)), 1
        ):
            print(i, name, flush=True)
    seal = frozen.seal()
    print("seal", seal, flush=True)
    grade(args.output, seal, paths)


if __name__ == "__main__":
    main()
