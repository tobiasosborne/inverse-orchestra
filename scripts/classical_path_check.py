"""Diagnose timing errors against a *post hoc* print traversal of the classical sample.

This is grading code. All diagnostic timing offsets below are reference-informed
and may never be used to alter a prediction or its first published grade.
"""

import argparse
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.score import Score

from .classical_gate import verify_seal
from .classical_grade import _metrics, inspect_xml, prediction_identity
from .classical_sample_grade import verify_sample
from .duet_data import dump

PRIOR = Path("runs/classical/first-seal.json")
SEALED = "e4b5cb7d73e0384133b72cd6862e57655e1aeabf4a9e61f65f5ee242fe60d3e0"
REF = Path("runs/classical/private/reference")
SAMPLE = "43199c2713ef404779f9506c29ce4eb09f9e1a07784eeb739c02760222831b3d"
GUIDE = "e1ba7cdac4ac777278c94a38bdf4bc66774cee286f7cbf172867d05994e29933"
SOURCE = Path("outputs/classical/integrated/concert.musicxml")
METRICS = ("pitch", "section", "part", "part_span", "spelled_span")


@dataclass(frozen=True)
class Window:
    start: Fraction
    stop: Fraction
    bars: tuple[int, ...]
    notes: tuple[dict, ...]


def windows(sample, guide):
    """Retain complete bar coverage only, replicating played occurrences."""
    parts, cells, reference = verify_sample(sample)
    count = Counter(k[1] for k in cells)
    lookup = defaultdict(list)
    for note in reference:
        lookup[note["bar"]].append(note)
    segments = []
    start = Fraction()
    occurrences = Counter()
    for entry in guide["occurrences"]:
        bar = entry["physical_bar"]
        duration = Fraction(entry["duration_quarters"])
        occurrences[bar] += 1
        if (
            duration <= 0
            or start != Fraction(entry["performance_offset_quarters"])
            or entry["occurrence"] != occurrences[bar]
            or not 1 <= bar <= sample["total_bars"]
        ):
            raise ValueError("Invalid print traversal")
        if count[bar] == len(parts):
            if any(cells[p, bar][1] != duration for p in parts):
                raise ValueError("Sample and traversal lengths differ")
            if segments and segments[-1].stop == start and bar == segments[-1].bars[-1] + 1:
                previous = segments.pop()
            else:
                previous = Window(start, start, (), ())
            notes = tuple(n | {"at": start + n["offset"]} for n in lookup[bar])
            segments.append(
                Window(
                    previous.start, start + duration, previous.bars + (bar,), previous.notes + notes
                )
            )
        start += duration
    if (
        start != Fraction(guide["total_notated_duration_quarters"])
        or len(occurrences) != sample["total_bars"]
        or sum(occurrences.values()) != guide["total_occurrences"]
    ):
        raise ValueError("Truncated traversal")
    return segments


def keys(notes, metric, shift=Fraction()):
    def key(n):
        pos = (n["at"] - shift, n["pitch"])
        if metric == "pitch":
            return pos
        if metric == "section":
            return (*pos, n["part"].split("D")[0])
        pos += (n["part"],)
        if metric == "part":
            return pos
        pos += (n["duration"],)
        if metric == "part_span":
            return pos
        if metric == "spelled_span":
            return (*pos, tuple(n["spelling"]))
        raise ValueError("Unknown note metric")

    return Counter(map(key, notes))


def grades(segments, prediction):
    """All parts in each completely verified window count, including extra sections."""
    origins = list(accumulate((length for _, length in prediction["grid"]), initial=Fraction()))
    events = sorted(
        (n | {"at": origins[n["bar"] - 1] + n["offset"]} for n in prediction["notes"]),
        key=lambda n: n["at"],
    )
    times = [n["at"] for n in events]
    intervals = []
    totals = defaultdict(Counter)
    for t in segments:

        def score(offset, metrics, t=t):
            i = bisect_left(times, t.start + offset)
            j = bisect_left(times, t.stop + offset)
            return {
                k: _metrics(
                    (keys(t.notes, k) & keys(events[i:j], k, offset)).total(), j - i, len(t.notes)
                )
                for k in metrics
            }

        base = score(Fraction(), METRICS)
        # An upper diagnostic on the local problem. Freeze one chosen shift
        # on pitch-onset F1 before measuring the stricter identities.
        offsets = [
            Fraction(i, 2)
            for i in range(-48, 49)
            if 0 <= t.start + i * Fraction(1, 2) and t.stop + i * Fraction(1, 2) <= origins[-1]
        ]
        options = sorted(
            ((score(delta, ["pitch"])["pitch"]["f1"] or 0, delta) for delta in offsets),
            key=lambda x: (-x[0], abs(x[1]), x[1]),
        )
        local = options[0][1] if options else Fraction()
        intervals.append(
            {
                "bars": list(t.bars),
                "at": str(t.start),
                "stop": str(t.stop),
                "unchanged": base,
                "best_local_offset_quarters": str(local),
                "runner_up_f1": options[1][0] if len(options) > 1 else None,
                "oracle_local": score(local, METRICS),
            }
        )
        for k, r in base.items():
            totals[k].update({a: r[a] for a in ("matched", "predicted", "reference")})
    pooled = {k: _metrics(c["matched"], c["predicted"], c["reference"]) for k, c in totals.items()}
    return {
        "unchanged": pooled,
        "windows": intervals,
        "total_quarters": str(origins[-1]),
        "scope": "complete sampled bars in print-only traversal, development diagnostic",
        "oracle": "shift windows independently by up to 24 quarters for diagnosis only. Windows can overlap.",
    }


def evaluate(dest, extra=None, digest=None):
    sealed = verify_seal(Path.cwd(), str(PRIOR), SEALED)
    _, _, roster = prediction_identity(Path.cwd(), sealed, str(SOURCE), file_sha256(SOURCE))
    available = {"sealed": (SOURCE, {k: c.code for k, c in roster.items()})}
    files = [
        PRIOR,
        SOURCE,
        Path(__file__),
        "scripts/classical_grade.py",
        "scripts/classical_sample_grade.py",
        "scripts/mahler_reference_grade.py",
        "scripts/classical_gate.py",
        "scripts/duet_data.py",
    ]
    if extra is not None:
        members = verify_run(Path.cwd(), extra, digest)
        ledger = extra / "edition/ledger.json"
        xml = extra / "edition/concert.musicxml"
        if not {str(ledger), str(xml)} <= members.keys():
            raise ValueError("Expected a sealed development ledger and concert MusicXML")
        available["development"] = (xml, {c.code: c.code for c in Score.load(ledger).chairs})
        files.extend([ledger, xml, extra / "seal.json"])
    sample, guide = REF / "sample.json", REF / "performance-order.json"
    if (file_sha256(sample), file_sha256(guide)) != (SAMPLE, GUIDE):
        raise ValueError("Different sample or print order")
    path = dest / "report.json"
    run = begin_run(
        Path.cwd(),
        dest,
        inputs=[*files, sample, guide],
        outputs=[path],
        settings={"first": SEALED, "development": digest, "oracle_half_steps": 48},
    )
    queries = windows(json.loads(sample.read_bytes()), json.loads(guide.read_bytes()))
    result = {
        name: grades(queries, inspect_xml(xml, ids)) for name, (xml, ids) in available.items()
    }
    dump(path, result)
    signature = run.seal()
    verify_run(Path.cwd(), dest, signature)
    for name, value in result.items():
        print(name, {k: round(r["f1"], 4) for k, r in value["unchanged"].items()})
    print("Diagnostic seal", signature)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--extra", type=Path)
    p.add_argument("--digest")
    args = p.parse_args()
    if bool(args.extra) != bool(args.digest):
        p.error("Supply both a development trial and its independent seal")
    evaluate(args.out, args.extra, args.digest)
