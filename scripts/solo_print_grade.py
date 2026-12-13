"""One complete independently transcribed solo line against audited, sealed concert MusicXML."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

import numpy as np

from experiments.provenance import begin_run, verify_run
from symphony.score import Score

from .classical_grade import _metrics, inspect_xml
from .duet_data import dump
from .urlicht_print import load

KEYS = {
    "initial": (
        "print-reference.json",
        "0e1d0db98005e362bf66b4a370b5e43895f0fc51df8d91797a158dd2e2cc0ef7",
    ),
    "corrected": (
        "print-reference-corrected.json",
        "4b5f2872a95823fb0994722cfa43a542756760a12628625fdf663c5b27d0647d",
    ),
}
PRIVATE = Path("runs/urlicht-print/private")


def sequence(found, expected):
    """Match only the order of pitches, with no octave forgiveness or timing constraint."""
    n, m = len(found), len(expected)
    lcs = np.zeros((n + 1, m + 1), int)
    distance = np.add.outer(np.arange(n + 1), np.arange(m + 1))
    for i, x in enumerate(found, 1):
        for j, y in enumerate(expected, 1):
            lcs[i, j] = lcs[i - 1, j - 1] + 1 if x == y else max(lcs[i - 1, j], lcs[i, j - 1])
            distance[i, j] = min(
                distance[i - 1, j] + 1, distance[i, j - 1] + 1, distance[i - 1, j - 1] + int(x != y)
            )
    return _metrics(int(lcs[-1, -1]), n, m) | {"levenshtein": int(distance[-1, -1])}


def totals(label, pred):
    a, b = Counter(label), Counter(pred)
    return _metrics((a & b).total(), b.total(), a.total())


def compare(target, data, raw):
    if not target["complete"] or target["unresolved"]:
        raise ValueError("A full staff is required")
    bars = [(tuple(b["meter"]), Fraction(b["length"])) for b in target["bars"]]
    source = [
        {
            "pitch": n["pitch"],
            "bar": n["bar"],
            "offset": Fraction(n["offset"]),
            "duration": Fraction(n["duration"]),
            "spelling": (n["step"], n["alter"], n["octave"]),
        }
        for n in target["notes"]
    ]

    def fields(events, grid):
        start = list(accumulate((length for _, length in grid), initial=Fraction()))
        rows = []
        for n in sorted(events, key=lambda e: (e["bar"], e["offset"])):
            i = n["bar"] - 1
            if not 0 <= i < len(grid) or not 0 <= n["offset"] < grid[i][1]:
                raise ValueError("Onset outside the declared bar")
            rows.append(
                (
                    n["pitch"],
                    start[i] + n["offset"],
                    n["duration"],
                    i,
                    n["offset"],
                    grid[i],
                    tuple(n["spelling"]),
                )
            )
        return rows

    ref = fields(source, bars)
    estimated = fields(data["notes"], data["grid"])
    if (
        len(estimated) != raw["written"]
        or data["grace_notes_excluded"]
        or data["unpitched_notes_excluded"]
    ):
        raise ValueError("The solo export must account for every selected pitched attack")

    def count(*indices):
        def project(rows):
            return [tuple(n[i] for i in indices) for n in rows]

        return totals(project(ref), project(estimated))

    pitches = [r[0] for r in ref]
    return {
        "bars": len(data["grid"]),
        "total_quarters": str(sum(b[1] for b in data["grid"])),
        "reference_bars": len(bars),
        "reference_quarters": str(sum(b[1] for b in bars)),
        "bar_shape": sum(x == y for x, y in zip(bars, data["grid"], strict=False)),
        "performed_pitch_order": sequence(raw["pitches"], pitches),
        "printed_pitch_order": sequence([r[0] for r in estimated], pitches),
        "elapsed_onset": count(0, 1),
        "elapsed_span": count(0, 1, 2),
        "bar_onset": count(0, 3, 4),
        "bar_onset_meter": count(0, 3, 4, 5),
        "exact": count(0, 2, 3, 4, 5, 6),
    }


def run(folder, seal, out):
    inputs = verify_run(Path.cwd(), folder, seal)
    xml, ledger = folder / "solo/concert.musicxml", folder / "solo/ledger.json"
    if not {str(xml), str(ledger)} <= inputs.keys():
        raise ValueError("An independently sealed solo score is required")
    output = out / "grades.json"
    sources = [
        "scripts/" + mod + ".py"
        for mod in (
            "classical_grade",
            "mahler_reference_grade",
            "urlicht_print",
            "duet_data",
            "solo_print_grade",
        )
    ]
    record = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *sources,
            folder / "seal.json",
            ledger,
            xml,
            "symphony/score.py",
            *(PRIVATE / name for name, _ in KEYS.values()),
        ],
        outputs=[output],
        settings={
            "forecast": seal,
            "first_answer": KEYS["initial"][1],
            "primary": "exact",
            "corrected_answer_saw_proxy": True,
            "development": True,
        },
    )
    score = Score.load(ledger)
    if len(score.chairs) != 1 or score.chairs[0].section != 12:
        raise ValueError("Need one distinct singing part")
    inspected = inspect_xml(xml, {score.chairs[0].code: "solo"})
    heard = sorted(score.attacks, key=lambda a: a.start)
    raw = {"pitches": [a.pitch for a in heard], "written": len(score.notes)}
    report = {
        k: compare(load(PRIVATE / name, digest)[0], inspected, raw)
        for k, (name, digest) in KEYS.items()
    }
    dump(output, report)
    digest = record.seal()
    verify_run(Path.cwd(), out, digest)
    for k, r in report.items():
        print(k, {m: r[m]["matched"] for m in r if isinstance(r[m], dict)})
    print("Print comparison seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("seal")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.run, a.seal, a.out)
