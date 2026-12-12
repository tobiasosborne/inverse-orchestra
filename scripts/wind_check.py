"""Audit published files before comparing them to the separate source editions."""

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter

from edition.check import audit, read

from .chorale_eval import SOURCE, TARGET, TRACKS, mixes, names
from .wind_book import FOLDERS, ROOT


def compare(folder, reference, tracks, annotations):
    xml = folder / "Concert-score.musicxml"
    prediction = read(xml)
    edition = read(reference)
    metrics = {
        "sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "reference": 0,
        "predicted": 0,
        "correct_grid": True,
        "correct_key_signature": True,
        "correct_parts": list(prediction) == names(tracks),
        "correct_rhythm": 0,
        "correct_with_pitch": 0,
        "correct_with_spelling": 0,
        "correct_with_fermatas": 0,
        "differences": [],
    }

    def values(notes, fields):
        return Counter(tuple(n[f] for f in fields) for n in notes)

    for part, role, track in zip(names(tracks), "SATB", tracks):
        octaves = {"01_fl": 1, "04_tba": -1}.get(track, 0)
        refbars, r, _ = edition[role]
        bars, p, _ = prediction[part]
        r = [dict(n, pitch=n["pitch"] + 12 * octaves, degree=n["degree"] + 7 * octaves) for n in r]
        metrics["reference"] += len(r)
        metrics["predicted"] += len(p)
        metrics["correct_grid"] &= [m[:2] for m in refbars] == [m[:2] for m in bars]
        metrics["correct_key_signature"] &= [m[2] for m in refbars] == [m[2] for m in bars]
        fields = ["measure", "offset", "duration"]
        for metric, extra in [
            ("correct_rhythm", []),
            ("correct_with_pitch", ["pitch"]),
            ("correct_with_spelling", ["degree"]),
            ("correct_with_fermatas", ["fermata"]),
        ]:
            fields += extra
            metrics[metric] += sum((values(r, fields) & values(p, fields)).values())
        with (annotations / (track + "_notes.csv")).open() as f:
            recorded = list(csv.DictReader(f))
        assert len(r) == len(recorded)
        for i, (wanted, perf) in enumerate(zip(r, recorded)):
            candidates = [n for n in p if n["start"] == wanted["start"]]
            actual = candidates[0] if candidates else {}
            changed = [f for f in fields if wanted[f] != actual.get(f)]
            if changed:
                metrics["differences"].append(
                    {
                        "staff": part,
                        "note": i + 1,
                        "performance_onset": float(perf["TIME"]),
                        "annotated_hz": float(perf["VALUE"]),
                        "fields": changed,
                        "expected": wanted,
                        "output": actual,
                    }
                )
    metrics["edition_match"] = bool(
        metrics["correct_parts"]
        and metrics["correct_grid"]
        and metrics["correct_key_signature"]
        and metrics["correct_with_fermatas"] == metrics["predicted"] == metrics["reference"]
    )
    return metrics


def main():
    report = {"exports": audit(ROOT)}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.chorale_check",
            str(ROOT / FOLDERS[0] / "Concert-score.musicxml"),
        ],
        check=True,
    )
    cases = {
        "quartet": compare(
            ROOT / FOLDERS[0],
            TARGET / "grading/reference.musicxml",
            TRACKS,
            TARGET / "grading/annotations",
        )
    }
    for label, name, tracks in mixes():
        folder = (ROOT / "Alternates" if label.startswith("alt") else ROOT) / FOLDERS[
            int(label[-1])
        ]
        cases[label] = compare(
            folder, SOURCE / name / (name + ".musicxml"), tracks, SOURCE / name / "annotations"
        )
    report["cases"] = cases
    for label, m in cases.items():
        print(label, {k: v for k, v in m.items() if k not in ("differences", "sha256")})
        print(Counter(field for d in m["differences"] for field in d["fields"]))
    (ROOT / "Audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
