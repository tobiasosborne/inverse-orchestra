"""Orchestral drafts from anonymous evidence, without access to any evaluation answers."""

import csv
from dataclasses import asdict
from pathlib import Path

from experiments.conductor import infer as conductor
from experiments.provenance import file_sha256
from experiments.sections.detect import events, infer, original
from experiments.sections.trained import load
from experiments.sections.views import VIEWS
from orchestra.parts import PERC

from .quantize import arrange
from .score import Score

ARMS = ("single", "joint", "desks")
RANKER = Path("outputs/conductor/study/learned.npz")
PROFILE = "38c22fdf8232729b1d0ff833d05ba1975810351ad64086a28487ec2fde4ebb58"
THRESHOLD = 0.25
UNISON = 0.30


def notes_by_method(blocks, weights, estimator):
    mix = blocks[0]
    guide = original(mix, weights)
    yield "single", guide
    evidence = infer(blocks, weights, estimator)
    # The unpitched track remains independent of the pitched estimators.
    drums = [e for e in guide if e.part == PERC]
    for name in ("joint", "desks"):
        notes = events(
            evidence,
            mix["env"],
            threshold=THRESHOLD,
            additional=True,
            duplicate=UNISON if name == "desks" else None,
        )
        yield name, sorted([*notes, *drums], key=lambda n: (n.start, n.pitch, n.chair))


def clock_for(mix, notes, ranker=RANKER):
    return conductor({"beat": mix["beat"], "env": mix["env"]}, notes, model=ranker)


def audit_csv(score, path):
    """Expose the actual written spans to the independent pitch-frame grader."""
    times = score.time([[n.start, n.stop] for n in score.notes])
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            (
                "staff",
                "desk",
                "voice",
                "midi_pitch",
                "measure",
                "tick",
                "length_ticks",
                "written_onset_s",
                "written_end_s",
                "heard_onset_s",
                "heard_end_s",
                "source",
            )
        )
        for (n, a), (start, stop) in zip(score.rows(), times, strict=True):
            measure, tick = score.locate(n.start)
            writer.writerow(
                (
                    a.chair.part.name,
                    a.chair.desk,
                    n.voice,
                    a.pitch,
                    measure + 1,
                    tick,
                    n.stop - n.start,
                    start,
                    stop,
                    a.start,
                    a.end,
                    a.source,
                )
            )


def edition(score, dest):
    """Machine-readable first edition. Typesetting is a separate, reversible step."""
    from .engraving import audit_midi, audit_musicxml, write_midi, write_musicxml

    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "ledger.json"
    score.save(file)
    restored = Score.load(file)
    if restored != score:
        raise ValueError("The score did not round-trip")
    xml = write_musicxml(score, dest / "concert.musicxml")
    audit_musicxml(score, xml)
    midi = write_midi(score, dest / "score.mid")
    audit_midi(score, midi)
    audit_csv(score, dest / "notes.csv")
    paths = [file, xml, midi, dest / "notes.csv"]
    return {
        "digests": {p.name: file_sha256(p) for p in paths},
        "chair_map": {c.code: asdict(c) for c in score.chairs},
        "written": len(score.notes),
        "proposed": len(score.attacks),
        "bars": len(score.bars),
        "onset_audit": score.alignment(),
    }


def drafts(bank, key, profile=PROFILE):
    """Yield each detector hypothesis and a performance-independent written reading."""
    weights, estimator = load(profile)
    blocks = [bank.load(v, key) for v in VIEWS]
    for method, notes in notes_by_method(blocks, weights, estimator):
        clock = clock_for(blocks[0], notes)
        yield method, arrange(notes, clock), clock
