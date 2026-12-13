"""A same-recording comparison with a separate pass through the published PHENICX scorer."""

import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from experiments.provenance import _write_record, begin_run, file_sha256, verify_run
from experiments.provenance.history import verify_history
from orchestra.corpus import ANNOTATIONS, reference
from orchestra.grade import counts, summarize
from orchestra.parts import PARTS, PERC
from symphony.score import Score

from .chamber_data import GRADING
from .chamber_grade import check_panel
from .chamber_reference import load_reference
from .chamber_round import RESULT
from .frontier_run import FIRST, PH, PH_KEYS, ROOT, recordings
from .part_motion_grade import PREVIOUS, RECEIPT
from .part_motion_predict import EVIDENCE, PIN

PUBLISHED = ROOT / "published"
EXTERNAL = PUBLISHED / "scripts/score.py"
SCORER_SHA = "873d0046f9ef2dd91ccffa9ad006b648c38203df0315e6e5caf6c9ed9193d67c"
CHAMBER = Path("outputs/chamber/verified-grade")
CHAMBER_GRADE = "2053b282927c8dc68847420419a9efb56087cbc57281d45a33fdac745e815a0b"
CHAMBER_SEAL = "3dc5c9703cbfd0731542e4f6eb3c025109a3eed3fae86476c85c4ed030471a2a"
METRICS = (
    "pitch50",
    "pitch100",
    "section50",
    "section100",
    "family50",
    "offset50",
    "section_offset50",
)
SECTIONS = {s.gm: i for i, s in enumerate(PARTS) if i != PERC} | {32: 11}
FAMILIES = {"Strings": 1, "Winds": 2, "Brass": 3, "Percussion": 4}


def mapped(notes, gm, *, family=False):
    """Retain every wrong label in the precision denominator."""
    out = np.asarray(notes, dtype=float).copy()
    if (
        out.ndim != 2
        or out.shape[1] != 4
        or not np.isfinite(out).all()
        or np.any(out[:, 1] < out[:, 0])
        or np.any(out[:, 2:] != out[:, 2:].round())
    ):
        raise ValueError("Invalid event table")
    for row in out:
        k = int(row[3])
        if gm:
            section = SECTIONS.get(k, -1)
            if family and k in (44, 45, 48, 49, 50, 51):
                row[3] = FAMILIES["Strings"]
                continue
            if family and 56 <= k <= 63:
                row[3] = FAMILIES["Brass"]
                continue
            if family and 64 <= k <= 79:
                row[3] = FAMILIES["Winds"]
                continue
        else:
            section = k
        if not -1 <= section < len(PARTS):
            raise ValueError("Unknown section")
        row[3] = FAMILIES.get(PARTS[section].family, -1) if family and section >= 0 else section
    return out


def measure(ref, notes, gm=False):
    if len(ref) == 0:
        raise ValueError("Missing reference")
    default = mapped(notes, gm)
    broader = mapped(notes, gm, family=True)
    family = mapped(ref, False, family=True)
    if np.any(family[:, 3] < 0):
        raise ValueError("Reference family is undefined")
    result = {}
    for m in METRICS:
        x, y = (family, broader) if m == "family50" else (ref, default)
        result[m] = counts(
            x,
            y,
            tol=0.05 if m.endswith("50") else 0.1,
            section=m.startswith(("family", "section")),
            offset="offset" in m,
        ).tolist()
    return result


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["work"]].append(r)
    if not groups:
        raise ValueError("Need a group")
    draws = np.random.default_rng(6251).integers(len(groups), size=(20000, len(groups)))
    summary = {}
    for metric in METRICS:
        report = {}
        for arm in ("ours", "other"):

            def f1(item, arm=arm, metric=metric):
                return summarize(item[arm][metric])["f1"]

            values = [float(np.mean([f1(item) for item in group])) for group in groups.values()]
            report[arm] = {
                "by_work": values,
                "mean": float(np.mean(values)),
                "recording_mean": float(np.mean([f1(r) for r in rows])),
                "pooled": summarize(np.sum([r[arm][metric] for r in rows], axis=0)),
            }
        delta = np.array(report["ours"]["by_work"]) - report["other"]["by_work"]
        summary[metric] = report | {
            "difference": float(np.mean(delta)),
            "interval": np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
            "wins": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
        }
    return {"works": list(groups), "recordings": len(rows), "summary": summary, "items": rows}


def table(events):
    return np.array(
        [[a.start, a.end, a.pitch, a.part] for a in events if a.part != PERC], float
    ).reshape(-1, 4)


def attempt(root, name):
    info = json.loads((root / "attempt.json").read_bytes())[name]
    if "failed" in info:
        return np.empty((0, 4)), info["failed"]
    values = np.load(root / (name + ".npy"), allow_pickle=False)
    if len(values) != info["notes"]:
        raise ValueError("Different number of predictions")
    return values, None


def local(folder, name, tracks, records, arm):
    prev = json.loads((PREVIOUS / "grades.json").read_bytes())["recordings"]
    old = json.loads((CHAMBER / "recordings.json").read_bytes())
    rows = []
    for key, wav in tracks.items():
        historical = {}
        if name == "bsed":
            work = wav.name[5:7]
            truth = reference(wav)[0]
            with np.load(EVIDENCE / "tables" / (key + ".npz"), allow_pickle=False) as data:
                original = data["single"][:, :4]
            historical = prev[key]["single"]
            rid = wav.stem[:9]
        else:
            entry = records[key]
            truth = table(load_reference(entry, GRADING, shift_controls=False).attacks)
            work, rid = entry["work"], entry["id"]
            original = table(Score.load(RESULT / "predictions" / key / "audio/ledger.json").attacks)
            for m, prior in old[rid]["scores"]["audio"].items():
                if m in METRICS:
                    historical[m] = [prior[k] for k in ("correct", "predicted", "reference")]
        scores = measure(truth, original)
        if any(
            scores[k] != historical[k] for k in ("pitch50", "pitch100", "section50", "section100")
        ):
            raise ValueError(f"Original grades did not reproduce on {rid}")
        comparison, error = attempt(folder / name / key, arm)
        rows.append(
            {
                "work": work,
                "recording": rid,
                "other_failure": error,
                "other": measure(truth, comparison, gm=True),
                "ours": scores,
            }
        )
    return aggregate(rows)


def official_scorer():
    if file_sha256(EXTERNAL) != SCORER_SHA or version("mir_eval") != "0.8.2":
        raise ValueError("Expected the pinned upstream score.py and mir_eval 0.8.2")
    spec = importlib.util.spec_from_file_location("dettato_benchmark", EXTERNAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official(folder, arm_name="dettato"):
    scorer = official_scorer()
    with (PUBLISHED / "results/per_recording.csv").open() as f:
        published = {r["id"]: r for r in csv.DictReader(f) if r["set"] == "phenicx"}
    metrics = ("onset", "frame", "offset")
    summary = json.loads((PUBLISHED / "results/summary.json").read_bytes())["per_set"]["phenicx"]
    result = {}
    for arm in (
        ("published", "dettato", "joint") if arm_name == "dettato" else ("published", arm_name)
    ):
        cases = {}
        for name, key in PH_KEYS.items():
            dest = folder / "phenicx" / key
            path = (
                PUBLISHED / "midi/phenicx" / (name + ".mid")
                if arm == "published"
                else dest / (arm + ".mid")
            )
            label = PH / "labels" / (name + ".npz")
            if (
                arm != "published"
                and "failed" in json.loads((dest / "attempt.json").read_bytes())[arm]
            ):
                cases[name] = {k: 0.0 for k in metrics} | {"failure": True}
                continue
            scored = scorer.score_recording(("phenicx", name, label, str(path)))
            if arm == "published":
                row = published[name]
                if any(f"{100 * scored[k]:.2f}" != row[k] for k in metrics) or any(
                    scored[k] != int(row[k]) for k in ("est_notes", "ref_notes")
                ):
                    raise ValueError("Could not reproduce Dettato reference results")
            elif scored["est_notes"] != len(np.load(dest / (arm + ".npy"), allow_pickle=False)):
                raise ValueError("MIDI serialization lost an attack")
            cases[name] = scored
        mean = {k: float(np.mean([v[k] for v in cases.values()])) for k in metrics}
        if arm == "published" and any(abs(100 * mean[k] - summary[k]) > 1e-10 for k in metrics):
            raise ValueError("Published PHENICX scores differ")
        result[arm] = {"cases": cases, "mean": mean}
    return result


def run(folder, seal, out, *, arm="dettato"):
    files = verify_run(Path.cwd(), folder, seal)
    waves = recordings()
    if json.loads((folder / "freeze.json").read_bytes())["settings"]["waves"] != {
        k: sorted(v) for k, v in waves.items()
    }:
        raise ValueError("Unrecognized sample")
    records = {r["files"][0]["sha256"]: r for r in check_panel(RESULT, CHAMBER_SEAL, False)}
    other = verify_run(Path.cwd(), EVIDENCE, PIN)
    old = verify_history(Path.cwd(), CHAMBER, CHAMBER_GRADE)
    previous = verify_run(Path.cwd(), PREVIOUS, RECEIPT)
    items = [
        Path(__file__),
        "scripts/frontier_run.py",
        "scripts/part_motion_predict.py",
        "scripts/part_motion_grade.py",
        "scripts/chamber_reference.py",
        "scripts/chamber_grade.py",
        "scripts/chamber_round.py",
        "scripts/chamber_data.py",
        "scripts/sections_audio.py",
        "orchestra/corpus.py",
        "orchestra/grade.py",
        "orchestra/parts.py",
        "symphony/score.py",
        "experiments/provenance/__init__.py",
        "experiments/provenance/history.py",
        "benchmarks/frontier.md",
        "benchmarks/chamber-seal.json",
        "benchmarks/urmp.json",
        *files,
        *other,
        *old,
        *previous,
        folder / "seal.json",
        folder / "freeze.json",
        RESULT / "seal.json",
        CHAMBER / "seal.json",
        PREVIOUS / "seal.json",
        EVIDENCE / "seal.json",
        *(ANNOTATIONS / (p.stem + ".csv") for p in waves["bsed"].values()),
        *(RESULT / "predictions" / key / "audio/ledger.json" for key in waves["urmp"]),
        *(v for v in GRADING.iterdir() if v.is_file()),
    ]
    if arm in ("dettato", "yourmt3"):
        items.extend(
            [
                EXTERNAL,
                PUBLISHED / "results/summary.json",
                PUBLISHED / "results/per_recording.csv",
                *(PUBLISHED / "midi/phenicx" / (n + ".mid") for n in PH_KEYS),
                *(PH / "labels" / (n + ".npz") for n in PH_KEYS),
            ]
        )
    report = out / "grades.json"
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=items,
        outputs=[report],
        settings={
            "forecast": seal,
            "arm": arm,
            "primary": "section50",
            "seed": 6251,
            "draws": 20000,
        },
    )
    d = {name: local(folder, name, waves[name], records, arm) for name in ("bsed", "urmp")}
    if arm in ("dettato", "yourmt3"):
        d["phenicx"] = official(folder, arm)
    _write_record(report, d)
    digest = frozen.seal()
    verify_run(Path.cwd(), out, digest)
    print("Grade seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--forecast", type=Path, default=FIRST)
    p.add_argument("--arm", choices=("dettato", "yourmt3"), default="dettato")
    p.add_argument("--out", type=Path, default=FIRST.parent / "grade")
    a = p.parse_args()
    run(a.forecast, a.seal, a.out, arm=a.arm)
