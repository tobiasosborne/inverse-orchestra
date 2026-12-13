"""Pack the three selected readers and choose operating points on released songs only."""

import argparse
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from experiments.lied.control import CALIBRATION, original, sources, stabilize
from experiments.lied.decode import Settings, decode
from experiments.lied.infer import DEFAULT
from experiments.lied.measure import count, summarize
from experiments.lied.network import VERSION, load
from experiments.lied.read import posterior
from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.singing import RATE
from experiments.singing.read import voiced
from scripts.lied_data import LEARN
from scripts.lied_fit import LEARNING_SEAL, ROOT, SEEDS, host, learning_rows, validation


def check_fit(folder, name):
    seal = file_sha256(folder / "seal.json")
    outputs = verify_run(Path.cwd(), folder, seal)
    settings = json.loads((folder / "freeze.json").read_text())["settings"]
    if settings["variant"] != name or settings["learning_seal"] != LEARNING_SEAL:
        raise ValueError(f"Different fitted variant at {folder}")
    target = folder / "singer.npz"
    return target, outputs[str(target)]


def choices(dev, models, device):
    legacy = original(device)
    examples = []
    for row, ref, x, n in dev:
        before = legacy.track(x)["ensemble"][:, :n]
        current = posterior(models, x, n, device)
        examples.append((row, ref, before, current))
    empty = np.empty((0, 4))
    controls = []
    for width in (0.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
        observations = [
            (row, ref, stabilize(p, width) if width else p) for row, ref, p, _ in examples
        ]
        for j in range(1, 20):
            cut = j / 20
            trials = [
                {**r, "counts": count(ref, voiced(p, cut), empty)} for r, ref, p in observations
            ]
            score = summarize(trials)["macro"]["pitch_f1"]
            controls.append({"cut": cut, "width": width, "pitch_f1": score})
    calibrated, smoothed = (
        max((r for r in controls if bool(r["width"]) == smooth), key=lambda r: r["pitch_f1"])
        for smooth in (False, True)
    )
    grid = []
    for bias in (0.0, 0.3, 0.45, 0.6, 0.75, 0.9, 1.2, 1.5):
        cfg = replace(Settings(), off=bias)
        trials = [{**r, "counts": count(ref, *decode(p, cfg))} for r, ref, _, p in examples]
        s = summarize(trials)["macro"]
        objective = (
            s["pitch_f1"]
            + 0.17 * s["attack_f1"]
            + 0.10 * s["hold_f1"]
            - 0.35 * max(0, s["piano_false_rate"] - 0.07)
        )
        grid.append({"off": bias, "objective": objective, **s})
    pick = max(grid, key=lambda r: r["objective"])
    params = {
        "calibrated": calibrated["cut"],
        "smooth": smoothed["cut"],
        "width": smoothed["width"],
    }
    return replace(Settings(), off=pick["off"]), params, {"controls": controls, "decoder": grid}


def pack(root, folder, device):
    host(device)
    training = learning_rows()
    fits = {k: check_fit(root / k, k) for k in SEEDS}
    frozen = begin_run(
        Path.cwd(),
        folder,
        inputs=[
            Path(__file__),
            "scripts/lied_fit.py",
            LEARN / "seal.json",
            CALIBRATION,
            "experiments/lied/decode.py",
            "experiments/lied/read.py",
            "experiments/lied/control.py",
            "experiments/lied/network.py",
            "experiments/lied/measure.py",
            *Path("experiments/singing").glob("*.py"),
            *[p for p, _ in sources()],
            *[p for p, _ in fits.values()],
            *[root / k / "seal.json" for k in fits],
        ],
        outputs=[
            folder / "model.json",
            folder / "calibration.json",
            *[folder / f"{k}.npz" for k in fits],
        ],
        settings={"device": device, "data": LEARNING_SEAL},
    )
    models = []
    entries = {}
    for k, (path, h) in fits.items():
        dest = folder / f"{k}.npz"
        shutil.copyfile(path, dest)
        models.append(load(dest, h, device))
        entries[dest.name] = h
    decoder, gates, report = choices(validation(training), models, device)
    manifest = {
        "version": VERSION,
        "rate": RATE,
        "models": entries,
        "decoder": asdict(decoder),
        "controls": gates,
    }
    for path, data in ((folder / "model.json", manifest), (folder / "calibration.json", report)):
        with path.open("x") as f:
            json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
    learning_rows()
    seal = frozen.seal()
    verify_run(Path.cwd(), folder, seal)
    print("Gates", gates, "decoder", decoder)
    print("Model", file_sha256(folder / "model.json"), "seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    pack(args.fits, args.out, args.device)
