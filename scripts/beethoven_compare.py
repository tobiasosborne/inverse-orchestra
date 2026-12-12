"""Grade the sealed baseline with the historical and exact written criteria."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

from orchestra.corpus import SPLIT
from orchestra.grade import counts as historical_counts
from orchestra.parts import REF_NAMES
from orchestra.pulse import Q

from .beethoven_audit import csv_rows, matches, score_csv_matches
from .beethoven_baseline import OUTPUT, digest
from .beethoven_grade import BSED, grade_written, load_reference, read_musicxml, tally


def _historical_reference(rows):
    return np.array(
        [
            (
                float(r["start_sec"]),
                float(r["end_sec"]),
                int(r["pitch"]),
                REF_NAMES[r["instrument"]],
                float(r["start_meas"]) % 1,
                100 * int(r["time_sig"].split("/")[0]) + int(r["time_sig"].split("/")[1]),
                float(r["end_meas"]) - float(r["start_meas"]),
            )
            for r in rows
        ]
    )


def _legacy_absolute(reference, prediction, reference_bars, prediction_bars):
    correct = 0
    for bar in set(reference_bars) & set(prediction_bars):
        values = historical_counts(
            reference[reference_bars == bar], prediction[prediction_bars == bar], written=True
        )
        correct += int(values[0])
    return tally(correct, len(prediction), len(reference))


def _symbolic(bar, position, duration, pitch, section, meter):
    return bar, position, duration, int(pitch), int(section), meter


def _note_key(note):
    return _symbolic(note.bar, note.position, note.duration, note.pitch, note.section, note.meter)


def _engraved_keys(rendered, coords, unit):
    divisor = Q * unit // 4
    for row, (bar, position, duration) in zip(rendered, coords, strict=True):
        meter = divmod(int(row[5]), 100)
        yield _symbolic(
            int(bar),
            Fraction(int(position), divisor),
            Fraction(int(duration), divisor),
            row[2],
            row[3],
            meter,
        )


def _exact_timed(reference, predicted_keys, predicted_onsets, rows):
    # Use the subset with corroborating symbolic alignment annotations. The
    # alignment supplies performance times only and can't move a written bar.
    _, exact, named, pairs = score_csv_matches(reference, rows)
    real_onsets = [float(row["start_sec"]) for row in rows]
    coverage = tally(len(pairs), len(reference.notes), len(rows))
    if not predicted_keys:
        return tally(0, 0, len(pairs)), coverage
    ref_keys = [_note_key(n) for n in reference.notes]
    pred_to_xml = {}
    for i, key in enumerate(ref_keys):
        pred_to_xml.setdefault(key, []).append(i)
    # Prune reference CSV rows to those that have some exact note in the
    # independent written ledger, then preserve all interchangeable unisons.
    related = np.array(sorted(j for _, j in pairs), dtype=int)
    accepted = {i for i, _ in pairs}
    csv_mask = exact[:, related]
    for i in accepted:
        if (named[i, related] & csv_mask[i]).any():
            csv_mask[i] &= named[i, related]
    eligible = np.zeros((len(predicted_keys), len(related)), dtype=bool)
    for i, key in enumerate(predicted_keys):
        for j in pred_to_xml.get(key, ()):
            if j in accepted:
                eligible[i] |= csv_mask[j]
    close = abs(np.subtract.outer(predicted_onsets, np.array(real_onsets)[related])) <= 0.10000001
    return tally(len(matches(eligible & close)), len(predicted_keys), len(pairs)), coverage


def _pool(records, metrics):
    return {
        k: tally(
            *(sum(r[k][field] for r in records) for field in ("correct", "predicted", "reference"))
        )
        for k in metrics
    }


def _saved_report(path, split, by_recording):
    data = json.loads(path.read_text())
    recorded = {key: values["engraved_written"] for key, values in data["per_recording"].items()}
    matches = []
    for key, counts in recorded.items():
        a = by_recording[key]["historical_local_elapsed"]
        if tuple(counts) != tuple(a[k] for k in ("correct", "predicted", "reference")):
            matches.append(key)
    return {
        "split": split,
        "sha256": digest(path),
        "pooled": data["pooled"]["engraved_written"],
        "compared_recordings": len(recorded),
        "counts_differ": matches,
    }


def compare(baseline=OUTPUT, root=BSED, historical_dir=Path("outputs")):
    seal_path = baseline / "seal.json"
    seal = json.loads(seal_path.read_text())
    refs = {i: load_reference(i, root) for i in range(1, 21)}
    aligned = root / "03_NoteAnnotations/Note-Level-Alignment"
    by_recording = {}
    for key, hashes in seal["files"].items():
        i = int(key[5:7])
        reference = refs[i]
        folder = baseline / key
        xml_path, data_path = folder / "score.musicxml", folder / "engraved.npz"
        if (
            digest(xml_path) != hashes["xml_sha256"]
            or digest(data_path) != hashes["engraved_sha256"]
        ):
            raise ValueError(f"Original prediction changed after sealing: {key}")
        with np.load(data_path) as f:
            rendered, coordinates, unit = f["rows"], f["coordinates"], int(f["unit"])
        # The old catalog labels P<section> as one folded section. Keep its
        # desk unassigned and let strict grading handle single-staff sections.
        if len(rendered):
            prediction = read_musicxml(xml_path)
            mapping = {k: (int(k[1:]), None) for k in prediction.parts}
            prediction = read_musicxml(xml_path, mapping)
        else:
            prediction = read_musicxml(xml_path)
        keys = list(_engraved_keys(rendered, coordinates, unit))
        if Counter(keys) != Counter(map(_note_key, prediction.notes)):
            raise ValueError(f"Engraved MusicXML disagrees with the original score ledger: {key}")
        rows = csv_rows(aligned / (key + ".csv"))
        legacy = _historical_reference(rows)
        label = int(reference.measures[0].label)
        ref_bars = np.floor([float(r["start_meas"]) for r in rows]).astype(int) - label
        result = grade_written(prediction, reference)
        result["historical_local_elapsed"] = tally(
            *map(int, historical_counts(legacy, rendered, written=True))
        )
        result["historical_absolute_elapsed"] = _legacy_absolute(
            legacy, rendered, ref_bars, coordinates[:, 0]
        )
        timed, coverage = _exact_timed(reference, keys, rendered[:, 0], rows)
        result["section_absolute_elapsed_covered"] = timed
        result["aligned_xml_coverage"] = coverage
        result["alignment_sha256"] = digest(aligned / (key + ".csv"))
        result["first_meter"] = prediction.measures[0].meter if prediction.measures else None
        result["reference_first_meter"] = reference.measures[0].meter
        by_recording[key] = result
    metrics = (
        "historical_local_elapsed",
        "historical_absolute_elapsed",
        "section_local",
        "section_absolute",
        "desk_absolute",
        "multi_desk_absolute",
        "section_absolute_elapsed_covered",
        "aligned_xml_coverage",
        "bar_grid",
    )
    pooled = {"all": _pool(list(by_recording.values()), metrics)}
    for split, indices in SPLIT.items():
        pooled[split] = _pool(
            [v for k, v in by_recording.items() if int(k[5:7]) in indices], metrics
        )
    historical_reports = {
        split: _saved_report(historical_dir / (split + ".json"), split, by_recording)
        for split in ("dev", "test")
        if (historical_dir / (split + ".json")).exists()
    }
    return {
        "seal_sha256": digest(seal_path),
        "pooled": pooled,
        "per_recording": by_recording,
        "historical_reports": historical_reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=OUTPUT)
    parser.add_argument("--root", type=Path, default=BSED)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/beethoven/baseline-comparison.json")
    )
    args = parser.parse_args()
    result = compare(args.baseline, args.root)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["pooled"]["test"], indent=2))


if __name__ == "__main__":
    main()
