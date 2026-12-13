"""Locate counting disagreements in sealed decisions. This is a grader-only diagnostic."""

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from fractions import Fraction
from itertools import groupby
from pathlib import Path

from experiments.provenance import begin_run, file_sha256, verify_run
from orchestra.parts import PERC
from symphony.score import PPQ, Score

from .duet_data import dump
from .festival_grade import DIGESTS, source, summary
from .mahler_reference_grade import read_musicxml, score
from .scherzo_grade import PANEL, RECEIPT, SAMPLE, SOURCE, forecasts
from .scherzo_print_validate import load_checked, validate

PRINT = Path("benchmarks/scherzo-print-receipt.json")
MIDI = Path("data/grading/3.mid")


def compare_lags(reference, estimated, lo, hi, shifts, tolerance=Fraction(1, 12)):
    """Keep predictions fixed in each block. Shift the reference window, scoring each key once."""
    shifts = tuple(shifts)
    if not lo < hi or tolerance < 0 or not shifts:
        raise ValueError("Invalid lag window")
    keys = defaultdict(list)
    for t, p in sorted(set(estimated)):
        if lo <= t < hi:
            keys[p].append(t)
    truth = defaultdict(list)
    earliest, latest = lo + min(shifts), hi + max(shifts)
    for t, p in sorted(set(reference)):
        if earliest <= t < latest:
            truth[p].append(t)
    total = sum(map(len, keys.values()))
    rows = []
    for offset in shifts:
        matched = available = 0
        for p, times in truth.items():
            i, j = bisect_left(times, lo + offset), bisect_left(times, hi + offset)
            available += j - i
            for t in keys.get(p, ()):
                expected = t + offset
                while i < j and times[i] < expected - tolerance:
                    i += 1
                if i < j and times[i] <= expected + tolerance:
                    matched += 1
                    i += 1
        rows.append({"quarter_shift": str(offset), **summary(matched, total, available)})
    return sorted(
        rows,
        key=lambda a: (-a["f1"], abs(Fraction(a["quarter_shift"])), Fraction(a["quarter_shift"])),
    )


def profile(ledger, reference, measures=12):
    """Report original and two best offsets. Adjacent windows may reuse reference notes."""
    if type(measures) is not int or measures < 1:
        raise ValueError("Expected a positive window width")
    # Convert once to common integer units for repeated searches.
    from math import lcm

    rate = lcm(12, PPQ, *(q.denominator for q, _ in reference))
    x = sorted({(n.start * (rate // PPQ), a.pitch) for n, a in ledger.rows() if a.part != PERC})
    y = sorted({(int(q * rate), p) for q, p in reference})
    offsets = list(range(-16 * rate, 16 * rate + 1, rate // 2))
    tx = [q for q, _ in x]
    ty = [q for q, _ in y]
    rows = []
    for i in range(0, len(ledger.bars), measures):
        last = min(len(ledger.bars), i + measures)
        a, b = ledger.bars[i].start, ledger.bars[last - 1].stop
        lo, hi = a * rate // PPQ, b * rate // PPQ
        choices = compare_lags(
            y[bisect_left(ty, lo - 16 * rate) : bisect_left(ty, hi + 16 * rate)],
            x[bisect_left(tx, lo) : bisect_left(tx, hi)],
            lo,
            hi,
            offsets,
            rate // 12,
        )
        for option in choices:
            option["quarter_shift"] = str(Fraction(int(option["quarter_shift"]), rate))
        rows.append(
            {
                "first_bar": i + 1,
                "through_bar": last,
                "time": [float(ledger.time(a)), float(ledger.time(b))],
                "zero": next(o for o in choices if o["quarter_shift"] == "0"),
                "best": choices[0],
                "second": choices[1],
            }
        )
    return rows


def local_print(ledger, path, gold):
    """Fit only an integer bar displacement in each independent print window."""
    active = {c.code: SOURCE[c] for c in ledger.chairs if c in SOURCE}
    events, meters = read_musicxml(path, active)
    masks = sorted({c["bar"] for c in gold["coverage"]})
    windows = []
    for _, group in groupby(enumerate(masks), key=lambda p: p[1] - p[0]):
        ids = [j for _, j in group]
        section = {k: [v for v in gold[k] if v["bar"] in ids] for k in ("coverage", "events")}
        rows = []
        for shift in range(-12, 13):
            estimate = [dict(v, bar=v["bar"] + shift) for v in events if v["bar"] + shift in ids]
            time = {(p, i + shift): m for (p, i), m in meters.items() if i + shift in ids}
            result = score(estimate, time, section)
            rows.append(
                {
                    "add_to_prediction": shift,
                    "onsets": result["pitch_onset"],
                    "exact": result["exact_written"],
                }
            )
        best = min(
            rows,
            key=lambda r: (
                -(r["onsets"]["f1"] or 0),
                abs(r["add_to_prediction"]),
                r["add_to_prediction"],
            ),
        )
        windows.append(
            {
                "bars": ids,
                "original": next(r for r in rows if not r["add_to_prediction"]),
                "diagnostic": best if best["onsets"]["reference"] else None,
            }
        )
    return windows


def run(out):
    _, _, pin, revisions = forecasts()
    files = revisions[pin["primary"]]
    if len(files) != 3 or file_sha256(MIDI) != DIGESTS[3]:
        raise ValueError("Missing complete source or known MIDI")
    _, xml, ledger = files
    sample = SAMPLE / "reference.json"
    selection = SAMPLE / "selection.json"
    receipt = json.loads(PRINT.read_bytes())
    report = out / "timing.json"
    freeze = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *files,
            selection,
            sample,
            PRINT,
            MIDI,
            PANEL,
            RECEIPT,
            Path(__file__),
            "symphony/score.py",
            "scripts/duet_data.py",
            "orchestra/parts.py",
            "scripts/scherzo_grade.py",
            "scripts/festival_grade.py",
            "scripts/mahler_reference_grade.py",
            "scripts/scherzo_print_validate.py",
        ],
        outputs=[report],
        settings={
            "stage": "post-hoc diagnostic",
            "forecast": pin["forecast"],
            "arm": pin["primary"],
        },
    )
    gold = load_checked(sample, receipt["reference.json"])
    validate(gold, load_checked(selection, receipt["selection.json"]))
    estimated = Score.load(ledger)
    truth = source(MIDI)
    timing = profile(estimated, truth)
    print_clips = local_print(estimated, xml, gold)
    dump(
        report,
        {
            "print": print_clips,
            "midi": timing,
            "meaning": "Diagnostic translation only. No submitted notes changed.",
        },
    )
    final = freeze.seal()
    verify_run(Path.cwd(), out, final)
    for k, g in groupby(timing, key=lambda row: row["best"]["quarter_shift"]):
        group = list(g)
        print(
            group[0]["first_bar"],
            group[-1]["through_bar"],
            k,
            round(min(r["best"]["f1"] for r in group), 3),
            round(max(r["best"]["f1"] for r in group), 3),
        )
    for window in print_clips:
        print(
            window["bars"],
            window["original"]["onsets"]["matched"],
            [
                (
                    row["add_to_prediction"],
                    row["onsets"]["matched"],
                    row["onsets"]["predicted"],
                    row["onsets"]["reference"],
                )
                for row in [window["diagnostic"]]
                if row
            ],
        )
    print("Drift study seal", final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
