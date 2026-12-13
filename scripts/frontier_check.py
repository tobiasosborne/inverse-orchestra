"""Cross-check emitted notes and expose a separate PHENICX instrument diagnostic."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.provenance import _write_record, begin_run, verify_run
from orchestra.corpus import reference
from orchestra.grade import summarize
from symphony.score import Score

from .chamber_data import GRADING, panels
from .chamber_reference import load_reference
from .frontier_grade import (
    EVIDENCE,
    PH,
    PH_KEYS,
    RESULT,
    attempt,
    mapped,
    measure,
    official_scorer,
    table,
)
from .frontier_run import FIRST, recordings

CHECKS = {
    "dettato": (
        FIRST,
        "7a642d3c95df1624e2e5ab2327ca4c38078c3435bff0997c6e6583b3184d6e70",
        FIRST.parent / "grade",
        "d9da666dff5f59cac1e639ac6e0661f41822bd4754a5e8c2e9ecbda5278e4d2a",
    ),
    "yourmt3": (
        FIRST.parent / "yourmt3",
        "efdcbddaba5d724a8ceaac55d6f1bf0ae174630a5ab5526af99ed56d17eae2b6",
        FIRST.parent / "yourmt3-grade",
        "9166e02ed94f3207d20d957f0adc18f5d024d9bd72b9da6bd23d94ea68b36f67",
    ),
}


def ordered(ref, estimate, seconds=0.05, section=True):
    """For each matching label, pair earliest feasible onsets in chronological order."""

    def partition(events):
        groups = defaultdict(list)
        for t, _, pitch, k in events:
            groups[(int(pitch), int(k) if section else None)].append(t)
        return groups

    actual, calls = partition(ref), partition(estimate)
    total = 0
    for label in actual.keys() & calls.keys():
        targets = sorted(actual[label])
        predictions = sorted(calls[label])
        i = j = 0
        while i < len(targets) and j < len(predictions):
            gap = targets[i] - predictions[j]
            if abs(gap) <= seconds + 1e-8:
                total += 1
                i += 1
                j += 1
            elif gap < 0:
                i += 1
            else:
                j += 1
    return [total, len(estimate), len(ref)]


def compare(original, baseline, saved):
    checks = 0
    for identity, notes in (("ours", original), ("other", baseline)):
        for mode, seconds in (
            ("pitch100", 0.1),
            ("pitch50", 0.05),
            ("section100", 0.1),
            ("section50", 0.05),
        ):
            if (
                ordered(saved["reference"], notes, seconds, mode.startswith("section"))
                != saved[identity][mode]
            ):
                raise ValueError(f"Different onset counts for {identity} {mode}")
            checks += 1
    return checks


def extra(wav, scorer):
    truth = scorer.drop_overlaps(scorer.load_refs(wav))
    if any(n["is_drum"] for n in truth):
        raise ValueError("Unexpected drum")
    return mapped([(n["onset"], n["offset"], n["pitch"], n["program"]) for n in truth], True)


def run(out):
    files = [
        Path(__file__),
        "scripts/frontier_grade.py",
        "scripts/frontier_run.py",
        "orchestra/corpus.py",
        "scripts/chamber_reference.py",
        "scripts/chamber_data.py",
        "orchestra/grade.py",
        "orchestra/parts.py",
        "experiments/provenance/__init__.py",
        "symphony/score.py",
    ]
    grades = {}
    for arm, (folder, seal, grade, grade_seal) in CHECKS.items():
        for directory, pin in ((folder, seal), (grade, grade_seal)):
            files.extend(verify_run(Path.cwd(), directory, pin))
            files.extend([directory / "seal.json", directory / "freeze.json"])
        spec = json.loads((grade / "freeze.json").read_bytes())
        if spec["settings"]["forecast"] != seal or spec["settings"]["arm"] != arm:
            raise ValueError("The grade and forecast do not correspond")
        files.extend(spec["inputs"])
        grades[arm] = json.loads((grade / "grades.json").read_bytes())
    report = out / "check.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        outputs=[report],
        settings={"study": "post hoc checks, not a new held-out result"},
    )
    records = {r["files"][0]["sha256"]: r for r in panels()["test"]}
    scorer = official_scorer()
    verified = 0
    diagnosis = {}
    for panel, paths in recordings().items():
        for index, (key, wav) in enumerate(paths.items()):
            if panel == "bsed":
                ref = reference(wav)[0]
                with np.load(EVIDENCE / "tables" / (key + ".npz"), allow_pickle=False) as data:
                    ours = data["single"][:, :4]
            elif panel == "urmp":
                ref = table(load_reference(records[key], GRADING, shift_controls=False).attacks)
                ours = table(Score.load(RESULT / "predictions" / key / "audio/ledger.json").attacks)
            else:
                piece = next(k for k, h in PH_KEYS.items() if h == key)
                ref = extra(PH / "labels" / f"{piece}.npz", scorer)
                ours, error = attempt(FIRST / panel / key, "joint")
                if error:
                    raise ValueError("Missing listener output")
                diagnosis[piece] = {"ours": measure(ref, ours)}
            for arm, (folder, *_) in CHECKS.items():
                calls, error = attempt(folder / panel / key, arm)
                if error:
                    raise ValueError("Missing baseline")
                if panel == "phenicx":
                    diagnosis[piece][arm] = measure(ref, calls, True)
                else:
                    saved = grades[arm][panel]["items"][index]
                    expected = wav.stem[:9] if panel == "bsed" else records[key]["id"]
                    if saved["recording"] != expected:
                        raise ValueError("Recording order changed")
                    verified += compare(ours, mapped(calls, True), saved | {"reference": ref})
    summary = {
        name: {
            metric: float(np.mean([summarize(v[name][metric])["f1"] for v in diagnosis.values()]))
            for metric in ("section50", "family50", "section_offset50", "pitch50")
        }
        for name in ("ours", *CHECKS)
    }
    _write_record(report, {"verified_tallies": verified, "phenicx": diagnosis, "means": summary})
    digest = frozen.seal()
    verify_run(Path.cwd(), out, digest)
    print("Verified", verified, "onset tallies", digest)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FIRST.parent / "checks")
    run(p.parse_args().out)
