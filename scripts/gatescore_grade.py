"""Re-read the sealed MusicXML and distinguish notation from playback gates."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

from experiments.provenance import file_manifest, file_sha256
from experiments.provenance.history import verify_history
from symphony.score import PPQ, Score

from .beethoven_grade import read_musicxml, tally
from .chamber_data import DEVELOPMENT, GRADING, panels, reference_files
from .chamber_reference import load_reference, locate_midi
from .duet_data import dump
from .external_duet_grade import paired
from .gatescore_observe import ARCHIVES
from .gatescore_predict import fixed
from .gatescore_quartets import PARTS
from .live_acquire import inventory
from .live_grader import _span, grid_coordinate, read_reference
from .live_midi import read_midi


def representable(value):
    return value is not None and (PPQ * value).denominator == 1


def compare(est, ref):
    """Count complete multisets. Unknown values stay in the denominator."""
    p = Counter(key for key, _ in est)
    r = Counter(key for key, _ in ref)
    legal = Counter(key for key, d in ref if representable(key[-1]) and representable(d))
    matched = (Counter(est) & Counter(ref)).total()
    return {
        "correct": matched,
        "predicted": p.total(),
        "reference": r.total(),
        "onsets": (p & r).total(),
        "available": (p & legal).total(),
        "legal": legal.total(),
    }


def truth_urmp(role, row):
    folder = DEVELOPMENT if role == "dev" else GRADING
    ref = load_reference(row, folder)
    if not ref.midi.notes:
        raise ValueError("Missing source MIDI")
    groups = {k: [] for k in ("elapsed", "nominal", "desk")}
    for n in ref.midi.notes:
        d = n.duration if n.duration and n.duration > 0 and not n.release_ambiguous else None
        key = n.pitch, n.chair.section
        groups["elapsed"].append(((*key, n.start), d))
        groups["desk"].append(((*key, n.chair.desk, n.start), d))
        loc = locate_midi(ref.midi, n.start)
        if loc is not None:
            groups["nominal"].append(((*key, *loc), d))
    return groups, file_manifest(Path.cwd(), reference_files(row, folder)), {}


def truth_live(ident):
    root, seal, _ = ARCHIVES["live"]
    folder = root / "grading"
    report = json.loads((folder / "report.json").read_text())
    source = folder / "alignment" / (ident + ".csv")
    path = folder / "midi" / (ident + ".mid")
    if (
        report["prediction_seal"] != seal
        or file_sha256(source) != report["reference_files"]["alignment/" + source.name]
        or file_sha256(path) != report["references"][ident]["midi_source_sha256"]
    ):
        raise ValueError("Changed live reference")
    ref = read_reference(source)
    raw = read_midi(path)
    groups = {
        "named": [((n.pitch, grid_coordinate(n.quarter)), n.named_duration) for n in ref.notes],
        "decimal": [((n.pitch, grid_coordinate(n.quarter)), _span(n.duration)) for n in ref.notes],
        "source": [((n.pitch, n.quarter), n.written_length) for n in raw.notes],
    }
    diag = ref.diagnostics
    return (
        groups,
        file_manifest(Path.cwd(), [source, path]),
        {
            "unknown_names": diag["unknown_named_durations"],
            "gate_ratio": diag["gate_over_named_median"],
            "raw_ppq": raw.diagnostics["ppq"],
            "known_raw": raw.diagnostics["releases_with_unambiguous_duration"],
        },
    )


def truth_quartet(path, variant):
    groups = {"desk" if variant == "assigned" else "pitch": []}

    def rational(value):
        return Fraction(float(value)).limit_denominator(9600)

    for begin, end, pitch, part in np.load(path, allow_pickle=False):
        c = PARTS[int(part)]
        key = (int(pitch), c.section, c.desk) if variant == "assigned" else (int(pitch),)
        groups[next(iter(groups))].append(((*key, rational(begin)), rational(end - begin)))
    return groups, file_manifest(Path.cwd(), [path]), {}


def written(score, metric):
    entries = []
    for n in score.notes:
        if metric == "nominal":
            key = (n.pitch, n.section, n.bar, n.meter, n.position)
        elif metric == "elapsed":
            key = (n.pitch, n.section, n.elapsed)
        elif metric == "desk":
            key = (n.pitch, n.section, n.desk, n.elapsed)
        else:
            key = (n.pitch, n.elapsed)
        entries.append((key, n.duration))
    return entries


def grade(job):
    kind, key, root, methods, row = job
    if kind == "chamber":
        role, record = row
        work, ident = record["work"], record["id"]
        refs, sources, extra = truth_urmp(role, record)
    elif kind == "live":
        work, ident = row["work"], row["id"]
        refs, sources, extra = truth_live(ident)
    else:
        path, work, kind = row
        ident = key
        refs, sources, extra = truth_quartet(path, kind)
    folder = root / "predictions" / key
    original = Score.load(folder / "original" / "ledger.json")
    lengths = {n.attack: n.stop - n.start for n in original.notes}
    results = {}
    for method in methods:
        src = folder / method
        ledger = Score.load(src / "ledger.json")
        fixed(original, ledger)
        xml = read_musicxml(
            src / "concert.musicxml", {c.code: (c.section, c.desk) for c in ledger.chairs}
        )
        expected = Counter(
            (a.pitch, a.part, a.chair.desk, n.start, n.stop) for n, a in ledger.rows()
        )
        parsed = Counter(
            (n.pitch, n.section, n.desk, n.elapsed * PPQ, (n.elapsed + n.duration) * PPQ)
            for n in xml.notes
        )
        if expected != parsed:
            raise ValueError(f"Tie-joined MusicXML differs from the ledger in {src}")
        results[method] = {
            metric: compare(written(xml, metric), truth) for metric, truth in refs.items()
        }
        results[method]["edits"] = {
            "lengths": sum(n.stop - n.start != lengths[n.attack] for n in ledger.notes),
            "ties": xml.diagnostics.get("joined_ties", 0),
            "extra_voices": sum(n.voice > 1 for n in ledger.notes),
        }
    return {
        "panel": kind,
        "key": key,
        "id": ident,
        "work": work,
        "sources": sources,
        "scores": results,
        "diagnostics": extra,
    }


def pool(rows, name, key):
    fields = Counter()
    for r in rows:
        fields.update(r["scores"][name][key])
    if key == "edits":
        return dict(fields)
    correct = fields["correct"]
    return (
        dict(fields)
        | tally(correct, fields["predicted"], fields["reference"])
        | {
            "conditional": correct / max(1, fields["onsets"]),
            "representable_conditional": correct / max(1, fields["available"]),
        }
    )


def summarize(rows, methods):
    works = sorted({r["work"] for r in rows})
    metrics = rows[0]["scores"]["original"]
    result = {}
    for key in metrics:
        result[key] = {}
        for name in methods:
            m = pool(rows, name, key)
            if key != "edits":
                per_work = {
                    k: np.mean([pool([row], name, key)["f1"] for row in rows if row["work"] == k])
                    for k in works
                }
                m["by_work"] = per_work
                m["macro"] = np.mean(list(per_work.values()))
                print(
                    key,
                    name,
                    m["correct"],
                    *(
                        round(m[v] * 100, 3)
                        for v in ("f1", "macro", "conditional", "representable_conditional")
                    ),
                    flush=True,
                )
            result[key][name] = m
        if key != "edits":
            result[key]["paired"] = paired(
                result[key]["full"]["by_work"], result[key]["original"]["by_work"]
            )
    return result


def run(root, seal, out, workers, strings):
    verify_history(Path.cwd(), root, seal)
    settings = json.loads((root / "freeze.json").read_text())["settings"]
    kind = settings["corpus"]
    methods = settings["methods"]
    if kind == "chamber":
        catalog = {
            r["files"][0]["sha256"]: (role, r) for role, rows in panels().items() for r in rows
        }
    elif kind == "live":
        catalog = {r["audio"]["sha256"]: r for r in inventory()["recordings"]}
    else:
        verify_history(Path.cwd(), strings, settings["source"])
        split = json.loads((strings / "split.json").read_text())
        catalog = {
            key + "-" + mode: (strings / "examples" / key / "truth.npy", row["composer"], mode)
            for key, row in split.items()
            if row["split"] == "study"
            for mode in ("assigned", "collapsed")
        }
    if sorted(catalog) != sorted(settings["keys"]):
        raise ValueError("Incomplete panel")
    with ProcessPoolExecutor(workers) as pool:
        rows = list(
            pool.map(grade, [(kind, key, root, methods, row) for key, row in catalog.items()])
        )
    populations = sorted({r["panel"] for r in rows})
    summaries = {k: summarize([r for r in rows if r["panel"] == k], methods) for k in populations}
    verify_history(Path.cwd(), root, seal)
    result = {
        "prediction_seal": seal,
        "status": "development",
        "rows": rows,
        "summary": summaries,
        "grade_sources": file_manifest(
            Path.cwd(),
            [
                Path(__file__),
                *(
                    Path("scripts") / (stem + ".py")
                    for stem in (
                        "beethoven_grade",
                        "chamber_reference",
                        "live_midi",
                        "live_grader",
                        "external_duet_grade",
                    )
                ),
            ],
        ),
    }
    if out.exists():
        if json.loads(out.read_text()) != result:
            raise ValueError("Preserve earlier grade")
    else:
        dump(out, result)
    print("Grades", file_sha256(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seal")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    p.add_argument("--strings", type=Path, default=Path("runs/gatescore/strings-final"))
    args = p.parse_args()
    run(args.root, args.seal, args.out, args.workers, args.strings)
