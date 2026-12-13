"""Select, replay and export local revisions. No reference material in this process."""

import argparse
import json
import resource
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import soundfile as sf

from experiments.provenance import begin_run, verify_run
from experiments.revision.challenge import CONTROLS
from experiments.revision.editor import DEFAULT_POLICY, Policy, changes, choose, write
from experiments.revision.matching import match
from experiments.revision.replay import audit, snapshot
from experiments.revision.tone import RATE, fit_players
from symphony.chamber import write_attacks
from symphony.transcribe import edition

from .duet_data import dump
from .revision_bank import BANK, load
from .revision_data import panel, read

OUT = Path("outputs/revision/round1")
BANK_SEAL = "cac25c4e21e56831eee2eef0e62d5643f2344c5bcaf046aff04d27ce011eb5d7"
LOOSE = Policy(0.024, 0.008, 0.024, 0.010, 0, False, False)


def decisions(notes, edits, study, folder, key):
    primary = choose(notes, edits, study)
    result = {
        "base": (),
        "joint": primary,
        "wave_veto": choose(notes, edits, study, replace(DEFAULT_POLICY, strict=True)),
        "no_veto": choose(notes, edits, study, replace(DEFAULT_POLICY, veto=False)),
        "loose": choose(notes, edits, study, LOOSE),
        "add": choose(notes, edits, study, kinds={"add"}),
        "drop": choose(notes, edits, study, kinds={"drop"}),
        "pitch": choose(notes, edits, study, kinds={"pitch"}),
        "parts": choose(notes, edits, study, kinds={"part", "swap"}),
    }
    result["rank_prior"] = match(notes, edits, primary, [e.prior for e in edits])
    for arm in CONTROLS:
        if arm == "joint":
            continue
        _, other = load(folder, key, arm)
        result["rank_" + arm] = match(notes, edits, primary, [x.improvement for x in other.trials])
    return result


def run_one(job):
    key, wav, bank, root = job
    start = time.monotonic()
    initial, y, _, clock = read(key, wav)
    reassembled, _ = write_attacks(initial.attacks, clock)
    if reassembled != initial:
        raise ValueError("The fixed chamber writer changed the unedited score")
    edits, study = load(bank, key, "joint")
    notes = initial.attacks
    choices = decisions(notes, edits, study, bank, key)
    dest = root / key
    dest.mkdir(parents=True)
    records = {"selected": choices, "outputs": {}}
    seen = {}
    for arm, idx in choices.items():
        if idx in seen:
            records["outputs"][arm] = seen[idx]
            continue
        if not idx:
            seen[idx] = {"arm": "base", "attacks": len(notes), "written": len(initial.notes)}
        else:
            events, _, _ = changes(notes, edits, study, idx)
            try:
                score = write(initial, events, clock)
                output = edition(score, dest / arm)
                seen[idx] = {"arm": arm, "attacks": len(events), "written": output["written"]}
            except Exception as exc:  # noqa: BLE001 - every export failure is recorded and scored
                seen[idx] = {"arm": arm, "failure": str(exc)}
        records["outputs"][arm] = seen[idx]

    players = fit_players(y, notes, len(y) / RATE * 0.35)
    stored = json.loads((bank / "trials" / key / "joint.json").read_text())
    if players.as_dict() != stored["players"]:
        raise ValueError("Opening fit changed")
    selected = choices["joint"]
    revised, params, _ = changes(notes, edits, study, selected)
    before, old = snapshot(y, notes, study.parameters, players, study.settings)
    after, new = snapshot(y, revised, params, players, study.settings)
    records["residual"] = audit(y, notes, study, selected, edits, old, new, DEFAULT_POLICY.drop)
    if selected:
        # The earlier passage is silent in these local diagnostic renders.
        for name, signal in (("before", before), ("after", after)):
            sf.write(dest / (name + ".wav"), signal, RATE, subtype="FLOAT")
    records.update(
        elapsed_s=time.monotonic() - start,
        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    dump(dest / "report.json", records)
    print(
        key[:9], Counter(edits[i].kind for i in selected), records["residual"]["actual"], flush=True
    )


def run(bank, seal, dest, workers):
    files = verify_run(Path.cwd(), bank, seal)
    inputs = [
        bank / "seal.json",
        *map(Path, files),
        *map(Path, json.loads((bank / "freeze.json").read_text())["inputs"]),
    ]
    inputs.extend(
        Path("experiments/revision") / (n + ".py") for n in ("editor", "replay", "matching")
    )
    inputs.extend(
        Path("symphony") / (n + ".py")
        for n in ("quantize", "placement", "chamber", "transcribe", "desks")
    )
    for folder in ("symphony/engraving", "symphony/expression"):
        inputs.extend(sorted(Path(folder).glob("*.py")))
    inputs.extend(
        [
            Path(__file__).relative_to(Path.cwd()),
            Path("experiments/chamber/length.py"),
            Path("orchestra/notation.py"),
        ]
    )
    data = panel()
    root = dest / "predictions"
    expected = [root / k / "report.json" for k in data]
    trial = begin_run(
        Path.cwd(),
        dest,
        inputs=inputs,
        outputs=expected,
        output_dirs=[root],
        settings={
            "bank": seal,
            "primary": "joint",
            "workers": workers,
            "policy": asdict(DEFAULT_POLICY),
            "loose": asdict(LOOSE),
        },
    )
    jobs = [(k, w, bank, root) for k, w in data.items()]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(run_one, jobs))
    digest = trial.seal()
    verify_run(Path.cwd(), dest, digest)
    print("Predictions", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--seal", default=BANK_SEAL)
    parser.add_argument("--dest", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    args = parser.parse_args()
    run(args.bank, args.seal, args.dest, args.workers)
