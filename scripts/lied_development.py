"""Measure controls on development songs and prepare a reviewable model identity."""

import argparse
import json
from pathlib import Path

import soundfile as sf

from experiments.lied.infer import DEFAULT
from experiments.lied.measure import Reference
from experiments.lied.study import CONTROLS, Study
from experiments.provenance import begin_run, file_sha256, verify_run
from scripts.lied_bundle import check_fit
from scripts.lied_data import DEV, HOME, LEARN
from scripts.lied_fit import LEARNING_SEAL, MODES, ROOT, SEEDS, host, learning_rows
from scripts.lied_grade import report, tally
from scripts.lied_infer import sources


def run(args):
    host(args.device)
    verify_run(Path.cwd(), args.bank, args.bank_seal)
    rows = learning_rows()
    fits = {k: check_fit(args.fits / k, k) for k in MODES}
    extra = {k: fits[k] for k in (*CONTROLS, "hu33", "sc06")}
    model = file_sha256(args.bank / "model.json")
    study = Study(args.bank, model, args.device, fits=extra)
    seals = {k: file_sha256(args.fits / k / "seal.json") for k in fits}
    lock = args.out / "study.json"
    scores = args.out / "scores.json"
    run = begin_run(
        Path.cwd(),
        args.out,
        inputs=[
            Path(__file__),
            *sources(),
            *study.paths,
            LEARN / "seal.json",
            args.bank / "seal.json",
            "scripts/lied_grade.py",
            "experiments/lied/measure.py",
            *[args.fits / k / "seal.json" for k in fits],
        ],
        outputs=[lock, scores],
        settings={"device": args.device, "learning": LEARNING_SEAL},
    )
    trials = {}
    for row in rows:
        if row["song"] not in DEV:
            continue
        wave, sr = sf.read(LEARN / "wav" / (row["wave"] + ".wav"), dtype="float32", always_2d=True)
        predictions = study.estimate(wave, sr)
        truth = Reference.load(LEARN / "csv" / (row["notes"] + ".csv"))
        for key, (pitch, _, notes) in predictions.items():
            trials.setdefault(key, []).append({**row, "counts": tally(truth, pitch, notes)})
    panels = report(trials)
    learning_rows()
    manifest = json.loads((args.bank / "model.json").read_text())
    identity = {
        "learning_seal": LEARNING_SEAL,
        "bank_seal": args.bank_seal,
        "model": model,
        "seals": {k: seals[k] for k in (*SEEDS, *CONTROLS)},
        "fits": {k: fits[k][1] for k in (*SEEDS, *CONTROLS)},
        "controls": manifest["controls"],
        "decoder": manifest["decoder"],
    }
    for file, data in (
        (lock, identity),
        (scores, {"methods": panels, "recordings": trials, "development_fits": seals}),
    ):
        with file.open("x") as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
    seal = run.seal()
    verify_run(Path.cwd(), args.out, seal)
    print("Selected", file_sha256(lock), "seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank_seal")
    parser.add_argument("--fits", type=Path, default=ROOT)
    parser.add_argument("--bank", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=HOME / "dev")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())
