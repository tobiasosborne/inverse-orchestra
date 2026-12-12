"""Post-opening written-clock study on frozen duet events. Never alters the original run."""

import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
from lxml import etree

from experiments.duet.write import count_events, ledger, playback, write
from experiments.metre.pulse import DEFAULT, Settings
from experiments.metre.score import arrange
from experiments.quartet.export import validator

from .duet_data import CACHE, DEV, GRADING, ROOMS, dump, rows, sha
from .duet_grade import SYMBOLIC, average
from .duet_round import folder, verify
from .duet_score import digests
from .duet_written import click_f1, written

OUT = Path("outputs/metre")
OPTIONS = {
    "fixed": DEFAULT,
    "flexible": Settings(0.77, 18, 2.35, 5),
    "smooth": Settings(0.74, 30, 1.95, 6),
}
# Controls do not enter the automatic choice of a clock setting.
CONTROLS = {
    "flat_prior": Settings(anchor=0.0),
    "no_phrases": Settings(phrase_cues=False),
    "simple_only": Settings(subdivision=False),
}
SETTINGS = OPTIONS | CONTROLS
ARMS = ("original", "fixed", "selected", *CONTROLS)


def inputs(role):
    verify(role)
    base = folder(role)
    if json.loads((base / "written.json").read_text())["files"] != digests(base):
        raise ValueError("Original notation or ledger changed")
    return {f: sha(base / f) for f in ("seal.json", "written.json")}


def infer(job):
    """No score, annotation, room or excerpt identifier enters the decoder."""
    role, key, option = job
    dest = OUT / option / key
    dest.mkdir(parents=True, exist_ok=True)
    file = dest / "score.musicxml"
    midi = dest / "playback.mid"
    with np.load(CACHE / (key + ".npz")) as f:
        evidence = {k: f[k] for k in ("beat", "base")}
    with np.load(folder(role) / "predictions" / (key + ".npz")) as f:
        events = f["fusion"]
    try:
        draft = arrange(evidence, events, settings=SETTINGS[option])
        write(draft, file)
        validator().assertValid(etree.parse(str(file)))
        if count_events(file) != Counter(ledger(draft)):
            raise ValueError("Score and ledger disagree")
        playback(draft, midi)
        record = {
            "events": ledger(draft),
            "bars": draft.bars.tolist(),
            "beats": draft.reading.beats.tolist(),
            "downbeats": draft.reading.down.tolist(),
            "pickup": draft.pickup,
            "meter": draft.reading.meter,
            "musicxml": sha(file),
            "midi": sha(midi),
        }
    except Exception as exc:  # noqa: BLE001 - a failed draft scores zero
        record = {"failure": str(exc)}
    dump(dest / "ledger.json", record)


def grade(role, r, option):
    key = r["id"]
    source = DEV if role == "dev" else GRADING
    root = folder(role) / "notation" if option == "original" else OUT / option
    dest = root / r["sha256"]
    record = json.loads((dest / "ledger.json").read_text())
    if "failure" in record:
        result = {k: {"f1": 0.0} for k in SYMBOLIC}
        result.update(meter=False, grid=False, failure=record["failure"])
    else:
        if record["musicxml"] != sha(dest / "score.musicxml") or record["midi"] != sha(
            dest / "playback.mid"
        ):
            raise ValueError("Export changed")
        result = written(source / (key + ".musicxml"), dest / "score.musicxml")
    with (source / (key + "_beats.csv")).open(encoding="utf-8-sig") as f:
        clicks = list(csv.DictReader(f))
    beats = [float(v["beat_time"]) for v in clicks]
    down = [float(v["beat_time"]) for v in clicks if v["beat_type"] == "db"]
    result.update(
        beat=click_f1(beats, record.get("beats", [])),
        down=click_f1(down, record.get("downbeats", [])),
        ledger=sha(dest / "ledger.json"),
    )
    return result


def select(dry_dev, held_out=None):
    """One clock setting for every room of the held-out performance."""
    fit = [v for k, v in dry_dev.items() if k != held_out]
    if not fit:
        raise ValueError("No independent development performances")
    return max(OPTIONS, key=lambda option: sum(row[option] for row in fit))


def summarize(items, arm):
    summary = {
        k: average([{"id": r["id"], "value": r[arm][k]["f1"]} for r in items])
        for k in (*SYMBOLIC, "beat", "down")
    }
    summary.update({k: sum(r[arm][k] for r in items) for k in ("meter", "grid")})
    summary["failures"] = sum("failure" in r[arm] for r in items)
    return summary


def paired(items, arm):
    """Resample whole performances, retaining the shared recording in all three rooms."""
    stats = average(
        [
            {"id": r["id"], "value": r[arm]["written"]["f1"] - r["original"]["written"]["f1"]}
            for r in items
        ]
    )
    delta = np.array(list(stats["by_piece"].values()))
    draws = np.random.default_rng(6251).choice(delta, (20000, len(delta))).mean(axis=1)
    return {
        "gain": stats["mean"],
        "interval": np.quantile(draws, (0.025, 0.975)).tolist(),
        "wins": int(sum(delta > 0)),
        "ties": int(sum(delta == 0)),
        "losses": int(sum(delta < 0)),
    }


def main():
    panel = {role: rows(role) for role in ("dev", "test")}
    sources = {role: inputs(role) for role in panel}
    dry = [r for r in panel["dev"] if r["room"] == "dry"]
    validator()
    with ProcessPoolExecutor(6) as pool:
        tuning = {("dev", r["sha256"], option) for r in dry for option in OPTIONS}
        list(pool.map(infer, sorted(tuning)))
        scores = {
            r["id"]: {option: grade("dev", r, option)["written"]["f1"] for option in OPTIONS}
            for r in dry
        }
        dev = {key: select(scores, key) for key in scores}
        selected = select(scores)
        jobs = set()
        for role, records in panel.items():
            for r in records:
                option = dev[r["id"]] if role == "dev" else selected
                jobs.update({(role, r["sha256"], name) for name in ("fixed", option, *CONTROLS)})
        dump(OUT / "selection.json", {"scores": scores, "dev": dev, "test": selected})
        list(pool.map(infer, sorted(jobs - tuning)))

    # Read the exposed references only once the settings and outputs are fixed.
    report = {
        "status": "post-opening development",
        "inputs": sources,
        "options": {k: asdict(v) for k, v in SETTINGS.items()},
        "selection": sha(OUT / "selection.json"),
        "code": {
            str(p): sha(p)
            for p in [Path("scripts/metre_study.py"), *Path("experiments/metre").glob("*.py")]
        },
    }
    for role, records in panel.items():
        items = []
        for r in records:
            option = dev[r["id"]] if role == "dev" else selected
            fixed = grade(role, r, "fixed")
            items.append(
                {
                    **r,
                    "option": option,
                    "original": grade(role, r, "original"),
                    "fixed": fixed,
                    "selected": fixed if option == "fixed" else grade(role, r, option),
                    **{control: grade(role, r, control) for control in CONTROLS},
                }
            )
        report[role] = {
            "entries": items,
            "overall": {arm: summarize(items, arm) for arm in ARMS},
            "paired": {arm: paired(items, arm) for arm in ("fixed", "selected")},
            "rooms": {
                room: {arm: summarize([r for r in items if r["room"] == room], arm) for arm in ARMS}
                for room in ROOMS
            },
        }
        for arm, m in report[role]["overall"].items():
            print(
                role,
                arm,
                *(
                    f"{key} {100 * m[key]['mean']:.2f}"
                    for key in ("written", "onset", "beat", "down")
                ),
                "meter",
                m["meter"],
                "grid",
                m["grid"],
                "failed",
                m["failures"],
            )
    dump(OUT / "study.json", report)
    print("Selected", dev, selected)
    print("Development report", sha(OUT / "study.json"))


if __name__ == "__main__":
    main()
