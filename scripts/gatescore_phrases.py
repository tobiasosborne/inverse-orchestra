"""Audit where lengths change on unambiguous exact onsets. No reference alignment."""

import argparse
import itertools
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.gatescore.values import DOTTED, options
from experiments.provenance import file_sha256
from experiments.provenance.history import verify_history
from symphony.score import PPQ, Score

from .chamber_data import DEVELOPMENT, GRADING, panels
from .chamber_reference import load_reference, locate_midi
from .duet_data import dump
from .gatescore_grade import (
    ARCHIVES,
    PARTS,
    grid_coordinate,
    inventory,
    read_reference,
    representable,
)


@dataclass(frozen=True)
class Event:
    part: object
    pitch: int
    start: Fraction
    length: Fraction | None
    cross: bool = False


def references(kind, key, score, strings):
    if kind == "chamber":
        role, row = next(
            (k, r) for k, rows in panels().items() for r in rows if r["files"][0]["sha256"] == key
        )
        target = load_reference(row, DEVELOPMENT if role == "dev" else GRADING).midi
        for n in target.notes:
            start = locate_midi(target, n.start)
            end = n.duration if n.duration and not n.release_ambiguous else None
            cross = bool(
                start
                and end
                and n.start + end
                > target.measures[start[0]].start + target.measures[start[0]].length
            )
            yield Event(n.chair, n.pitch, n.start, end, cross)
    elif kind == "live":
        ident = next(r["id"] for r in inventory()["recordings"] if r["audio"]["sha256"] == key)
        target = read_reference(ARCHIVES["live"][0] / "grading" / "alignment" / (ident + ".csv"))
        for n in target.notes:
            onset = grid_coordinate(n.quarter)
            if onset is not None:
                yield Event(n.section, n.pitch, onset, n.named_duration)
    else:
        folder = strings / "examples" / key.split("-")[0]
        width = Fraction(score.bars[0].full, PPQ)
        for t, b, pitch, part in np.load(folder / "truth.npy", allow_pickle=False):
            a = Fraction(float(t)).limit_denominator(9600)
            end = Fraction(float(b)).limit_denominator(9600)
            yield Event(PARTS[int(part)], int(pitch), a, end - a, end > (a // width + 1) * width)


def assess(incumbent, editions, events, staff):
    """Classify a gap by the next distinct reference entry on the same part."""

    def key(player, pitch, start):
        return player if staff else None, pitch, start

    grouped = defaultdict(list)
    by_part = defaultdict(lambda: defaultdict(set))
    for n in events:
        grouped[key(n.part, n.pitch, n.start)].append(n)
        by_part[n.part][n.start].add(n.pitch)
    successor = {}
    for part, line in by_part.items():
        attacks = sorted(line)
        for a, b in itertools.pairwise(attacks):
            successor[part, a] = b
    heard = [key(a.chair, a.pitch, Fraction(n.start, PPQ)) for n, a in incumbent.rows()]
    freq = Counter(heard)
    bank = options(incumbent)
    available = np.split(bank.length, bank.first[1:])
    lengths = {k: {w.attack: w.stop - w.start for w in s.notes} for k, s in editions.items()}
    stats = defaultdict(Counter)
    for i, slot in enumerate(heard):
        if freq[slot] != 1 or len(grouped[slot]) != 1:
            continue
        target = grouped[slot][0]
        if not representable(target.length) or target.length <= 0:
            continue
        duration = int(target.length * PPQ)
        tags = ["unique"]
        if duration in DOTTED:
            tags.append("dotted_value")
        if target.cross:
            tags.append("through_bar")
        nxt = successor.get((target.part, target.start))
        if nxt is not None:
            stop = target.start + target.length
            tags.append("gap" if stop < nxt else "join" if stop == nxt else "overlap")
            if target.pitch in by_part[target.part][nxt]:
                tags.append("repeat")
        ix = incumbent.notes[i].attack
        record = {k: int(values[ix] == duration) for k, values in lengths.items()}
        record.update(
            total=1,
            available=int(duration in available[i]),
            gained=int(record["full"] > record["original"]),
            lost=int(record["full"] < record["original"]),
        )
        for tag in tags:
            stats[tag].update(record)
    return stats


def run(root, seal, out, strings):
    verify_history(Path.cwd(), root, seal)
    settings = json.loads((root / "freeze.json").read_text())["settings"]
    kind = settings["corpus"]
    if kind == "quartet":
        verify_history(Path.cwd(), strings, settings["source"])
    totals = defaultdict(lambda: defaultdict(Counter))
    for key in settings["keys"]:
        source = root / "predictions" / key
        label = kind if kind != "quartet" else key.split("-")[1]
        scores = {
            name: Score.load(source / name / "ledger.json")
            for name in ("original", "rules", "prior", "full")
        }
        baseline = scores["original"]
        events = references(kind, key, baseline, strings)
        result = assess(baseline, scores, events, label in ("assigned", "chamber"))
        for group, counts in result.items():
            totals[label][group].update(counts)
    report = {"seal": seal, "source": file_sha256(Path(__file__)), "summary": totals}
    if out.exists():
        if json.loads(out.read_text()) != report:
            raise ValueError("Preserve earlier diagnostics")
    else:
        dump(out, report)
    print("Phrase audit", file_sha256(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--strings", type=Path, default=Path("runs/gatescore/strings-final"))
    a = p.parse_args()
    run(a.root, a.seal, a.out, a.strings)
