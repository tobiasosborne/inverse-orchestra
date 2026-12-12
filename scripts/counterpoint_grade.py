"""Grade every reserved quartet prediction at its original absolute score position."""

import argparse
import json
import zipfile
from pathlib import Path

from experiments.counterpoint.reading import ARMS

from .counterpoint_data import OUT, REFERENCES
from .counterpoint_reference import read
from .counterpoint_round import PRED, verify
from .external_duet_grade import paired
from .quartet_data import archive, digest, dump
from .quartet_grade import marks, summarize
from .strings_grade import xml


def aggregate(rows):
    summaries = {arm: summarize(rows, arm) for arm in ARMS}
    work = {arm: r["written_part"]["by_work"] for arm, r in summaries.items()}
    gains = {k: paired(work[k], work["linked"]) for k in ARMS[1:]}
    conditional = paired(
        {k: work["both"][k] - work["calibration"][k] for k in work["both"]},
        {k: work["rhythm"][k] - work["linked"][k] for k in work["both"]},
    )
    return {"methods": summaries, "vs_linked": gains, "interaction": conditional}


def grade(seal):
    panel = verify(seal)
    lock = REFERENCES / "opened.json"
    if lock.exists():
        if json.loads(lock.read_text())["seal"] != seal:
            raise ValueError("Already released with different predictions")
    else:
        dump(lock, {"seal": seal, "first_reader": digest(Path(__file__))})
    rows = []
    unique = {}
    failures = {}
    with zipfile.ZipFile(archive()) as files:
        for r in panel:
            f = REFERENCES / (r["id"] + ".krn")
            reference = files.read("krn/" + f.name)
            if f.exists() and f.read_bytes() != reference:
                raise ValueError("Reference changed on disk")
            if not f.exists():
                f.write_bytes(reference)
            try:
                ref = read(f)
            except Exception as exc:  # noqa: BLE001 - enumerate every reader failure on the sealed panel
                failures[r["id"]] = repr(exc)
                continue
            scores = {}
            for arm in ARMS:
                path = PRED / r["sha256"] / arm
                record = json.loads((path / "record.json").read_text())
                value = marks(ref, {} if "failure" in record else xml(path / "score.musicxml"))
                if "failure" in record:
                    value["failure"] = record["failure"]
                scores[arm] = value
            row = {**r, "reference": digest(f), "scores": scores}
            rows.append(row)
            unique.setdefault(r["sha256"], row)
    if failures:
        dump(REFERENCES / "parse_failures.json", failures)
        raise ValueError(f"{len(failures)} references require repair before reporting")
    if panel != verify(seal):
        raise ValueError("Changed panel")
    result = {
        "seal": seal,
        "grader": digest(Path(__file__)),
        "reader": digest(Path("scripts/counterpoint_reference.py")),
        "entries": rows,
        "all": aggregate(rows),
        "distinct": aggregate(list(unique.values())),
    }
    f = OUT / "results.json"
    if f.exists():
        if json.loads(f.read_text()) != json.loads(json.dumps(result, default=lambda v: v.item())):
            raise ValueError("Regrading disagrees")
    else:
        dump(f, result)
    for cohort in ("all", "distinct"):
        summary = result[cohort]
        for name, value in summary["methods"].items():
            print(
                cohort,
                name,
                *(
                    round(value[m]["macro"] * 100, 3)
                    for m in ("written_part", "attack_part", "written")
                ),
                value["meter_lengths"],
                len(value["failed"]),
            )
        for name, r in summary["vs_linked"].items():
            print(name, r["delta"], r["interval"], r["wins"], r["losses"])
    print("Results", digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal", help="SHA-256 printed at the end of inference")
    grade(p.parse_args().seal)
