"""Re-read sealed live and chamber scores. References have no role in prediction."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

from experiments.provenance import begin_run, file_sha256, verify_run
from scripts.beethoven_grade import read_musicxml
from scripts.chamber_data import DEVELOPMENT, GRADING, panels, reference_files
from scripts.chamber_metrics import _exact_counts, grade_written, summarize_panel
from scripts.chamber_reference import load_reference
from scripts.entrance_inputs import LIVE
from scripts.entrance_predict import DEST, dump
from scripts.live_acquire import INVENTORY, inventory
from scripts.live_grade import _clock_grade
from scripts.live_grader import _live_panel, read_attacks, read_reference
from scripts.live_midi import read_midi
from symphony.score import Score

GRADE = LIVE / "grading"
HISTORY = "ff9aea7d7f7c177e40f01cdaf9e0ee871f61fa466e94c17475f247e809f34aae"
PRIMARY = (
    "elapsed_pitch_onset",
    "elapsed_pitch_span",
    "elapsed_pitch_named_span",
    "clock_within_eighth_quarter",
)
OLD = ("elapsed_pitch_onset", "elapsed_section_onset", "nominal_absolute_section_span")


def livejob(job):
    row, root = job
    ident = row["id"]
    key = row["audio"]["sha256"]
    source = LIVE / "predictions" / key / "ungrouped"
    notes = read_attacks(source / "attacks.json")
    info = sf.info(LIVE / "inputs/audio" / f"{key}.wav")
    reference = read_reference(
        GRADE / "alignment" / f"{ident}.csv", frames=info.frames, sample_rate=info.samplerate
    )
    midi = read_midi(GRADE / "midi" / f"{ident}.mid")
    folder = root / "live" / key
    records = json.loads((folder / "report.json").read_bytes())["exports"]
    grades = {}
    cache = {}
    for name, item in records.items():
        dest = item.get("folder")
        if dest not in cache:
            if dest is None:
                attempt = {"failure": item["failure"]}
            else:
                score = Score.load(folder / dest / "ledger.json")
                if score.attacks != notes:
                    raise ValueError("Changed pitch-only observations")
                attempt = {
                    "clock": item["clock"],
                    "musicxml": str(Path(dest) / "concert.musicxml"),
                    "part_map": {c.code: [c.section, c.desk] for c in score.chairs},
                }
            cache[dest] = _clock_grade(folder, attempt, reference, notes, midi, None, "ungrouped")
        grades[name] = cache[dest]
    return ident, grades


def oldjob(job):
    row, labels, root = job
    key = row["files"][0]["sha256"]
    folder = root / "chamber" / key
    reference = load_reference(row, labels)
    records = json.loads((folder / "report.json").read_bytes())["exports"]
    grades, cache = {}, {}
    for name, item in records.items():
        dest = item.get("folder")
        if dest not in cache:
            written = None
            if dest is not None:
                score = Score.load(folder / dest / "ledger.json")
                mapping = {c.code: (c.section, c.desk) for c in score.chairs}
                written = read_musicxml(
                    folder / dest / "concert.musicxml", mapping, concert_pitch=True
                )
            out = grade_written(written, reference)
            notes = written.notes if written is not None else ()
            out["elapsed_pitch_onset"] = _exact_counts(
                ((n.pitch, n.elapsed) for n in notes),
                ((n.pitch, n.start) for n in reference.midi.notes),
            )
            cache[dest] = {k: out[k] for k in OLD}
        grades[name] = cache[dest]
    return row["id"], grades


def summarize(results, rows, live=False):
    keys = next(iter(results.values())).keys()

    def arm(name):
        return {r["id"]: results[r["id"]][name] for r in rows}

    summary = {}
    for name in keys:
        base = "ranked" if name == "updated_rank" else "original"
        metric = _live_panel if live else summarize_panel
        stats = metric(arm(name), rows, control=arm(base))
        summary[name] = stats
        print(
            name,
            *[round(stats["work_balanced"][k]["mean_f1"], 4) for k in (PRIMARY if live else OLD)],
        )
    return summary


def grade(root, seal, out, workers):
    artifacts = verify_run(Path.cwd(), root, seal)
    if file_sha256(GRADE / "report.json") != HISTORY:
        raise ValueError("Wrong historical grade")
    report = json.loads((GRADE / "report.json").read_bytes())
    rows = inventory()["recordings"]
    old = []
    refs = []
    for row in rows:
        ident = row["id"]
        csv = GRADE / "alignment" / f"{ident}.csv"
        midi = GRADE / "midi" / f"{ident}.mid"
        if (
            file_sha256(csv) != report["reference_files"]["alignment/" + csv.name]
            or file_sha256(midi) != report["references"][ident]["midi_source_sha256"]
        ):
            raise ValueError("Changed live reference")
        refs.extend([csv, midi])
    for split, panel in panels().items():
        labels = DEVELOPMENT if split == "dev" else GRADING
        for row in panel:
            old.append((row, labels, root))
            refs.extend(reference_files(row, labels))
    run = begin_run(
        Path.cwd(),
        out,
        inputs=[
            *artifacts,
            *refs,
            INVENTORY,
            Path(__file__),
            GRADE / "report.json",
            root / "seal.json",
            "scripts/live_grader.py",
            "scripts/live_grade.py",
            "scripts/live_midi.py",
            "scripts/chamber_metrics.py",
            "scripts/chamber_reference.py",
            "scripts/beethoven_grade.py",
            "scripts/chamber_data.py",
            "benchmarks/urmp.json",
        ],
        outputs=[out / "recordings.json", out / "summary.json"],
        settings={"development": True, "prediction": seal},
    )
    with ProcessPoolExecutor(workers) as executor:
        live = dict(executor.map(livejob, [(r, root) for r in rows]))
        chamber = dict(executor.map(oldjob, old))
    for k, v in live.items():
        for metric in PRIMARY:
            if v["original"][metric] != report["per_recording"]["ungrouped"]["original"][k][metric]:
                raise ValueError("Did not reproduce historical pitch-only grade")
    dump(out / "recordings.json", {"live": live, "chamber": chamber})
    print("LIVE")
    summary = {"live": summarize(live, rows, True)}
    for split, panel in [*panels().items(), ("all", [r for r, l, d in old])]:
        print(split)
        summary[split] = summarize(chamber, panel)
    dump(out / "summary.json", summary)
    print("Grade seal", run.seal())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seal")
    p.add_argument("--root", type=Path, default=DEST)
    p.add_argument("--out", type=Path, default=Path("outputs/entrance/first-grade"))
    p.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    a = p.parse_args()
    grade(a.root, a.seal, a.out, a.workers)
