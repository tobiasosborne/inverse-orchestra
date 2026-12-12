"""Engrave and independently grade conductor clocks on the exposed KRAISLER panel."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from lxml import etree

from experiments.conductor import Clock
from experiments.conductor.clock import beat_size
from experiments.duet.pulse import Reading
from experiments.duet.score import Draft, hands, line, positions
from experiments.duet.write import count_events, ledger, playback, write
from experiments.quartet.export import validator
from orchestra.notation import tonality
from orchestra.pulse import Q

from . import duet_data as duet
from .conductor_data import audio, dump, sha, verify
from .conductor_grade import historical, paired
from .conductor_study import OUT
from .duet_written import written


def arrange(clock, notes):
    """Reuse the fixed duet allocator on the selected beat grid.

    The duet writer supports one signature and whole-beat pickups. Reject
    unsupported clocks explicitly and count them as failed editions.
    """
    meter = clock.meters[0]
    unit = beat_size(meter)
    if len(set(clock.meters)) > 1 or clock.pickup % unit:
        raise ValueError("The fixed duet writer cannot represent this meter or pickup")
    q = np.arange(0, clock.bars[-1] + unit / 2, unit)
    beats = clock.time(q)
    choice = Reading(beats, meter, int(clock.pickup / unit), round(4 * meter[0] / meter[1] / unit))
    ticks = round(unit * Q)
    starts, slots, times, triplets = positions(notes, beats, ticks)
    groups = []
    for k in (0, 1):
        unique = {}
        for start, row in zip(starts, notes, strict=True):
            if row[3] == k:
                unique.setdefault(start, {})[row[2]] = row
        groups.append([(a, list(v.values())) for a, v in sorted(unique.items())])
    treble, bass = hands(groups[0])
    staffs = [
        line(seq, slots, times, ticks, i == 0) for i, seq in enumerate((groups[1], treble, bass))
    ]
    key, mode = tonality([n for staff in staffs for ch in staff for n in ch.notes])
    bars = np.rint(clock.bars * Q).astype(int)
    return Draft(choice, beats, bars, staffs, triplets, key, mode, round(clock.pickup * Q))


def save(job):
    dest, r = job
    verify(r)
    _, notes = audio(r)
    key = r["sha256"]
    readings = json.loads((dest / "predictions" / (key + ".json")).read_text())
    clocks = {k: Clock.from_dict(v[0]) for k, v in readings.items()}
    clocks["historical"] = historical(r)
    output = {}
    seen = {}
    for arm, clock in clocks.items():
        identity = clock.meters, clock.pickup, tuple(clock.times), tuple(clock.quarters)
        if identity in seen:
            output[arm] = seen[identity]
            continue
        folder = dest / "duet" / key / arm
        folder.mkdir(parents=True)
        try:
            draft = arrange(clock, notes)
            file, midi = folder / "score.musicxml", folder / "score.mid"
            write(draft, file)
            validator().assertValid(etree.parse(str(file)))
            if count_events(file) != Counter(ledger(draft)):
                raise ValueError("MusicXML and ledger disagree")
            playback(draft, midi)
            dump(folder / "ledger.json", {"events": ledger(draft), "clock": clock.as_dict()})
            record = {"arm": arm, "files": {p.name: sha(p) for p in sorted(folder.iterdir())}}
        except Exception as exc:  # noqa: BLE001 - record and grade all failures
            record = {"arm": arm, "failure": str(exc)}
        output[arm] = seen[identity] = record
    return output


def infer(dest, workers):
    seal = json.loads((dest / "seal.json").read_text())
    data = [(dest, dict(r, role="test", corpus="duet")) for r in duet.rows("test")]
    (dest / "duet").mkdir(exist_ok=False)
    for _, r in data:
        key = r["sha256"]
        if sha(dest / "predictions" / (key + ".json")) != seal["predictions"][key]:
            raise ValueError("Changed prediction")
    validator()
    with ProcessPoolExecutor(workers) as executor:
        records = {
            r["sha256"]: res for (_, r), res in zip(data, executor.map(save, data), strict=True)
        }
    dump(dest / "written.json", {"seal": sha(dest / "seal.json"), "files": records})
    print("Duet seal", sha(dest / "written.json"))


def grade(dest):
    state = json.loads((dest / "written.json").read_text())
    if state["seal"] != sha(dest / "seal.json"):
        raise ValueError("Changed clock seal")
    metrics = ("written", "onset", "hands", "spelling")
    result = []
    for r in duet.rows("test"):
        key = r["sha256"]
        reference = duet.GRADING / (r["id"] + ".musicxml")
        scores = {}
        for arm, entry in state["files"][key].items():
            if "failure" in entry:
                scores[arm] = {k: {"f1": 0.0} for k in metrics} | entry
                continue
            folder = dest / "duet" / key / entry["arm"]
            if entry["files"] != {p.name: sha(p) for p in folder.iterdir()}:
                raise ValueError("Changed written score")
            scores[arm] = written(reference, folder / "score.musicxml")
        result.append(dict(r, reference=sha(reference), scores=scores))
    summary = {}
    for arm in result[0]["scores"]:
        group = [r["scores"][arm] for r in result]
        summary[arm] = {k: np.mean([s[k]["f1"] for s in group]) for k in metrics} | {
            "failures": sum("failure" in s for s in group)
        }
        print(arm, {k: round(float(v), 4) for k, v in summary[arm].items()})
    gains = {
        work: np.mean(
            [
                r["scores"]["learned"]["written"]["f1"] - r["scores"]["historical"]["written"]["f1"]
                for r in result
                if r["id"] == work
            ]
        )
        for work in sorted({r["id"] for r in result})
    }
    dump(
        dest / "duets.json",
        {
            "written": sha(dest / "written.json"),
            "clips": result,
            "summary": summary,
            "paired": paired(gains),
        },
    )
    print("Duets", sha(dest / "duets.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=OUT / "study")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    infer(args.dest, args.workers)
    grade(args.dest)
