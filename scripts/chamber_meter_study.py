"""Freeze anonymous chamber clock predictions and grade only the development panel."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.conductor import Clock
from experiments.conductor import alternatives as conductor_candidates
from experiments.sections.views import PRIMARY, Views
from orchestra.parts import PARTS
from symphony.engraving import audit_musicxml, write_musicxml
from symphony.quantize import arrange
from symphony.score import Attack, Chair

DEV_INPUTS = Path("runs/chamber/dev.json")
TIMBRE = {
    0: "flute",
    1: "oboe",
    2: "clarinet",
    3: "bassoon",
    4: "french_horn",
    5: "trumpet",
    6: "trombone",
    8: "violin",
    9: "viola",
    10: "cello",
    11: "double_bass",
    17: "tuba",
}


def _sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _write(path, record):
    path.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _material():
    panel = json.loads(DEV_INPUTS.read_text())
    if len(panel) != 10:
        raise ValueError("Expected the ten anonymous development recordings")
    return panel


def _fixed_attacks(d, subset, roster):
    """Use the same direct timbre decisions for every clock candidate."""
    sections = np.array(sorted(set(roster)), dtype=int)
    names = d["instruments"].tolist()
    columns = [names.index(TIMBRE[int(p)]) for p in sections]
    timbre = d["prob"][np.ix_(subset, columns)]
    pitches = d["meta"][subset, 2]
    lower = [PARTS[p].low for p in sections]
    upper = [PARTS[p].high for p in sections]
    valid = (pitches[:, None] >= lower) & (pitches[:, None] <= upper)
    # Range informs only the fixed timbre control. Fallback retains an
    # observation when it falls beyond every published instrument range.
    ranks = timbre - 2 * ~valid
    attacks = []
    for i, j in zip(subset, ranks.argmax(1), strict=True):
        a, b, p = d["meta"][i, :3]
        confidence = float(np.clip(d["repair"][i], 0, 1))
        attacks.append(
            Attack(
                float(a),
                float(b),
                int(p),
                Chair(int(sections[j])),
                70,
                confidence,
                float(np.clip(d["prob"][i, columns[j]], 0, 1)),
                int(i),
            )
        )
    return attacks


def _predict(job):
    key, roster, root, method, count = job
    views = Views(views=(PRIMARY,))
    d = views.load(PRIMARY, key)
    ids = np.flatnonzero(d["repair"] > 0)
    notes = d["meta"][ids, :3]
    acoustic = {"beat": d["beat"], "env": d["env"]}
    attacks = _fixed_attacks(d, ids, roster)
    provenance = {
        "acoustic_attacks": len(attacks),
        "acoustic_cache_sha256": _sha256(views.path(PRIMARY, key)),
    }
    folder = root / key
    folder.mkdir()
    try:
        if method == "baseline":
            anonymous = np.column_stack((notes, np.zeros(len(notes))))
            clocks = conductor_candidates(acoustic, anonymous, limit=count)
        else:
            from experiments.chamber_meter import alternatives

            clocks = alternatives(acoustic, notes, limit=count)
    except (ValueError, ArithmeticError) as exc:
        return key, provenance | {"failure": str(exc), "candidates": []}
    candidates = []
    for i, clock in enumerate(clocks):
        record = {"clock": clock.as_dict()}
        try:
            score = arrange(attacks, clock)
            path = folder / f"{i:02}.musicxml"
            write_musicxml(score, path)
            audit_musicxml(score, path)
            record.update(
                {
                    "file": path.name,
                    "sha256": _sha256(path),
                    "part_map": {c.code: [c.section, c.desk] for c in score.chairs},
                    "written_notes": len(score.notes),
                }
            )
        except (ValueError, ArithmeticError) as exc:
            record["failure"] = str(exc)
        candidates.append(record)
    return key, provenance | {"candidates": candidates}


def predict(output, method="baseline", limit=8, workers=1):
    panel = _material()
    if not 1 <= workers <= 5 or limit < 1:
        raise ValueError("Expected one to five workers and a positive candidate limit")
    output.mkdir(parents=True)
    jobs = ((key, roster, output, method, limit) for key, roster in panel.items())
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = dict(pool.map(_predict, jobs))
    sources = [
        Path(__file__),
        Path("symphony/quantize.py"),
        *sorted(Path("experiments/conductor").glob("*.py")),
    ]
    if method == "chamber":
        sources.extend(sorted(Path("experiments/chamber_meter").glob("*.py")))
    _write(
        output / "seal.json",
        {
            "split": "development",
            "method": method,
            "limit": limit,
            "roster_sha256": _sha256(DEV_INPUTS),
            "prediction_sources": {str(p): _sha256(p) for p in sources},
            "recordings": records,
        },
    )
    print(f"Sealed {len(records)} development predictions in {output}")


def _reference_anchors(reference):
    """Unique ordered partnerships between independent reference pitch sequences."""
    from .chamber_reference import _sequence_agreement

    pairs = []
    for chair in reference.chairs:
        score = [n for n in reference.midi.notes if n.chair == chair]
        played = [n for n in reference.attacks if n.chair == chair]
        _, forced = _sequence_agreement(
            np.array([n.pitch for n in score], dtype=int),
            np.array([n.pitch for n in played], dtype=int),
        )
        pairs.extend((played[j].start, float(score[i].start)) for i, j in forced)
    return np.array(pairs, float).reshape(-1, 2)


def _clock_grade(record, anchor, reference):
    from .beethoven_grade import tally

    measure_count = len(reference.midi.measures)
    if record is None:
        return {
            "clock_within_eighth_quarter": tally(0, 0, len(anchor)),
            "clock_within_half_quarter": tally(0, 0, len(anchor)),
            "nominal_metre_at_bar": tally(0, 0, measure_count),
            "written_bars": 0,
            "reference_bars": measure_count,
        }
    c = Clock.from_dict(record["clock"])
    inferred = c.position(anchor[:, 0])
    residual = np.abs(inferred - anchor[:, 1])
    known = c.meters
    actual = [m.meter for m in reference.midi.measures]
    return {
        "clock_within_eighth_quarter": tally(
            int((residual <= 0.125).sum()), len(anchor), len(anchor)
        ),
        "clock_within_half_quarter": tally(int((residual <= 0.5).sum()), len(anchor), len(anchor)),
        "nominal_metre_at_bar": tally(
            sum(a == b for a, b in zip(known, actual)), len(known), len(actual)
        ),
        "median_abs_clock_error_quarters": float(np.median(residual)) if len(residual) else None,
        "clock_source": c.source,
        "first_meter": known[0],
        "reference_first_meter": actual[0] if actual else None,
        "predicted_opening_seconds": float(c.times[0]),
        "predicted_opening_pickup_quarters": c.pickup,
        "written_bars": len(known),
        "reference_bars": len(actual),
    }


def grade(output, report_path, control_path=None):
    from .chamber_data import DEVELOPMENT, panels
    from .chamber_metrics import grade_musicxml, summarize_panel
    from .chamber_reference import load_reference

    seal_path = output / "seal.json"
    seal = json.loads(seal_path.read_text())
    if seal["split"] != "development" or seal["roster_sha256"] != _sha256(DEV_INPUTS):
        raise ValueError("Expected a sealed prediction on the unchanged development panel")
    rows = panels()["dev"]
    if set(seal["recordings"]) != {row["files"][0]["sha256"] for row in rows}:
        raise ValueError("Incomplete development predictions")
    primary, reports = {}, {}
    for row in rows:
        key = row["files"][0]["sha256"]
        item = seal["recordings"][key]
        reference = load_reference(row, DEVELOPMENT)
        anchor = _reference_anchors(reference)
        reports[row["id"]] = []
        for c in item["candidates"]:
            xml = output / key / c["file"] if c.get("file") else None
            if xml is not None and _sha256(xml) != c["sha256"]:
                raise ValueError("Saved MusicXML changed after sealing")
            metrics = grade_musicxml(xml, reference, part_map=c.get("part_map"))
            reports[row["id"]].append(
                metrics
                | _clock_grade(c, anchor, reference)
                | {k: c[k] for k in ("failure",) if k in c}
            )
        primary[row["id"]] = (
            reports[row["id"]][0]
            if reports[row["id"]]
            else grade_musicxml(None, reference) | _clock_grade(None, anchor, reference)
        )
    keys = (
        "elapsed_section_onset",
        "elapsed_section_span",
        "nominal_absolute_section_onset",
        "nominal_absolute_section_span",
        "corroborated_absolute_section_onset",
        "corroborated_absolute_section_span",
        "clock_within_eighth_quarter",
        "clock_within_half_quarter",
        "nominal_metre_at_bar",
    )
    oracles = {
        k: {
            name: max(values or [primary[name]], key=lambda a: a[k]["f1"])[k]
            for name, values in reports.items()
        }
        for k in keys
    }
    control = None
    if control_path is not None:
        comparison = json.loads(control_path.read_text())
        if comparison["split"] != "development":
            raise ValueError("Expected development control grades")
        control = comparison["recordings"]
    graders = (
        Path(__file__),
        Path("scripts/chamber_metrics.py"),
        Path("scripts/chamber_reference.py"),
        Path("scripts/beethoven_grade.py"),
    )
    report = {
        "split": "development",
        "seal_sha256": _sha256(seal_path),
        "method": seal["method"],
        "grade_sources": {str(p): _sha256(p) for p in graders},
        "control_sha256": _sha256(control_path) if control_path else None,
        "recording_mean_absolute_bar_error": float(
            np.mean([abs(r["written_bars"] - r["reference_bars"]) for r in primary.values()])
        ),
        "first": summarize_panel(primary, rows, control=control),
        "recordings": primary,
        "alternatives": reports,
        "per_metric_candidate_ceiling": {
            k: summarize_panel({i: {k: v} for i, v in vals.items()}, rows)["work_balanced"][k]
            for k, vals in oracles.items()
        },
    }
    _write(report_path, report)
    for k in keys:
        item = report["first"]["work_balanced"][k]
        ceiling = report["per_metric_candidate_ceiling"][k]
        mean = item["mean_f1"]
        print(
            f"{k:<40} {mean if mean is not None else float('nan'):7.2%}  ceiling {ceiling['mean_f1']:7.2%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_subparsers(dest="stage", required=True)
    p = stage.add_parser("predict")
    p.add_argument("output", type=Path)
    p.add_argument("--method", choices=("baseline", "chamber"), default="baseline")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--workers", type=int, default=1)
    g = stage.add_parser("grade")
    g.add_argument("output", type=Path)
    g.add_argument("report", type=Path)
    g.add_argument(
        "--against", type=Path, help="Development control report for a paired work bootstrap"
    )
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.output, args.method, args.limit, args.workers)
    else:
        grade(args.output, args.report, args.against)


if __name__ == "__main__":
    main()
