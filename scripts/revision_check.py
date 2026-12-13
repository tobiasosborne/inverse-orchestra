"""Check sealed waveform controls and the public API on the same development inputs."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from experiments.provenance import begin_run, verify_run
from experiments.revision import revise
from experiments.revision.audition import render
from experiments.revision.calibration import Model
from experiments.revision.editor import changes
from experiments.revision.tone import RATE, Players, Voice
from symphony.score import Chair, Score

from .duet_data import dump
from .revision_bank import BANK, load
from .revision_crossfit import DEST as CROSS
from .revision_crossfit import FIT, FIT_SEAL, checked_models
from .revision_crossgrade import SEAL as CROSS_SEAL
from .revision_data import CROSSFIT, PASSES, Listening, panel, read
from .revision_grade import SEAL
from .revision_round import OUT

DEST = Path("outputs/revision/check")


def replay(key, bank, output):
    """Reproduce with/without recordings without loading the input WAV."""
    report = json.loads((output / key / "report.json").read_text())
    selected = report["selected"]["joint"]
    if not selected:
        return
    original = Score.load(CROSSFIT / "predictions" / key / "unisons/ledger.json")
    data = json.loads((bank / "trials" / key / "joint.json").read_text())
    fitted = data["players"]
    if fitted["version"] != "inverse-orchestra/revision-1":
        raise ValueError("Unexpected player layout")
    voices = []
    for row in fitted["voices"]:
        code = row["chair"]
        voices.append(
            Voice(
                Chair(int(code[1:3]), int(code[4:])),
                row["tuning_cents"],
                np.asarray(row["shape"]),
                row["examples"],
            )
        )
    players = Players(tuple(voices), fitted["fit_end_seconds"])
    edits, study = load(bank, key, "joint")
    new, parameters, _ = changes(original.attacks, edits, study, selected)
    for name, events, states in (
        ("before", original.attacks, study.parameters),
        ("after", new, parameters),
    ):
        samples = render(events, states, players, data["samples"])
        saved, sr = sf.read(output / key / (name + ".wav"), dtype="float32")
        if sr != RATE or not np.array_equal(samples, saved):
            raise ValueError("Saved waveform controls did not replay")


def verify(job):
    key, wav, bank, base, cross, fold = job
    replay(key, bank, base)
    listener = Listening()
    score, y, evidence, clock = read(key, wav, listener)
    received = revise(score, y, evidence, clock=clock)
    direct = base / key
    chosen = json.loads((direct / "report.json").read_text())
    if tuple(chosen["selected"]["joint"]) != received.selected:
        raise ValueError("Edit selection changed")
    if received.selected and Score.load(direct / "joint/ledger.json") != received.score:
        raise ValueError("Primary edition changed")
    d = listener.read(wav, key)
    views = [listener.views.load(v, key) for v in PASSES]
    roster = tuple(c.section for c in score.chairs)
    model = Model.load(fold)
    updated, decision, prob = model.apply(score, y, d, views, roster, clock=clock)
    expected = json.loads((cross / key / "report.json").read_text())
    if not np.allclose(expected["scores"]["joint"], prob, rtol=0, atol=1.0e-10):
        raise ValueError("Candidate probabilities changed")
    stored = expected["methods"]["joint"]
    if list(decision.add) != stored["add"] or list(decision.drop) != stored["drop"]:
        raise ValueError("Calibrated selection changed")
    path = stored["path"]
    if (score if path == "base" else Score.load(cross / key / path / "ledger.json")) != updated:
        raise ValueError("Calibrated ledger changed")
    return {
        "direct": len(received.selected),
        "addition": len(decision.add),
        "removal": len(decision.drop),
        "audition": bool(received.selected),
    }


def run(args):
    chosen = verify_run(Path.cwd(), args.round, args.round_seal)
    calibrated = verify_run(Path.cwd(), args.cross, args.cross_seal)
    mapping, models = checked_models(args.fit, args.fit_seal)
    data = panel()
    inputs = [
        *map(Path, chosen),
        *map(Path, calibrated),
        *models,
        Path(__file__).relative_to(Path.cwd()),
        args.round / "seal.json",
        args.cross / "seal.json",
    ]
    trial = begin_run(
        Path.cwd(),
        args.dest,
        inputs=inputs,
        outputs=[args.dest / "api.json"],
        settings={
            "primary": args.round_seal,
            "calibration": args.cross_seal,
            "models": args.fit_seal,
        },
    )
    jobs = [
        (
            k,
            w,
            args.bank,
            args.round / "predictions",
            args.cross / "predictions",
            args.fit / "models" / mapping[k] / "joint.npz",
        )
        for k, w in data.items()
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        report = dict(zip(data, pool.map(verify, jobs), strict=True))
    dump(args.dest / "api.json", report)
    digest = trial.seal()
    verify_run(Path.cwd(), args.dest, digest)
    print("API and replay", len(report), "recordings", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round", type=Path, default=OUT)
    parser.add_argument("--round-seal", default=SEAL)
    parser.add_argument("--cross", type=Path, default=CROSS)
    parser.add_argument("--cross-seal", default=CROSS_SEAL)
    parser.add_argument("--fit", type=Path, default=FIT)
    parser.add_argument("--fit-seal", default=FIT_SEAL)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 7))
    run(parser.parse_args())
