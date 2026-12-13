"""Fix vocal operating points, commit predictions from mixture bytes, then score separately."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from experiments.provenance import begin_run, verify_run
from experiments.singing.measure import metrics, tally
from experiments.singing.read import METHODS, Reader, voiced

from .duet_data import dump

HOME = Path("runs/singing")
ROOT = HOME / "v1"
DATA = ROOT / "dev"
DEV_LOCK = "d7b579d0115a8e47b777cefeabf2d958854b0d2bb8b13046ed3b88506b4db41d"
TRAIN = {
    158: "3a062f0b919ebddb787d970645f6e8ad952096c1fc5fceeb8941637462c0e159",
    241: "8bd1aa89092a6eb719db9c2361f6d2bf3089bfc39bcb4565b731c3fe40a584fb",
    763: "b30d7efa650d1fc58bcc27b1d356dd0b62406674d9c0693c502e4966609c2066",
}
DECISION = HOME / "cuts"


def models():
    for seed, seal in TRAIN.items():
        folder = HOME / f"fit-{seed}"
        outputs = verify_run(Path.cwd(), folder, seal)
        model = folder / "singer.npz"
        yield model, outputs[str(model)]


def sources():
    return [
        Path(__file__),
        "scripts/duet_data.py",
        "benchmarks/singing.md",
        "benchmarks/singing-decision.md",
        *(
            Path("experiments/singing") / k
            for k in ("__init__.py", "network.py", "measure.py", "read.py")
        ),
    ]


def batch_read(reader, files, batch=16):
    tracks = {k: [] for k in METHODS}
    for lo in range(0, len(files), batch):
        mix = []
        for path in files[lo : lo + batch]:
            with np.load(path, allow_pickle=False) as data:
                mix.append(data["audio"])
        for name, p in reader.read(np.stack(mix)).items():
            tracks[name].append(p)
    return {k: np.concatenate(v) for k, v in tracks.items()}


def calibrate(home, device):
    files = verify_run(Path.cwd(), DATA, DEV_LOCK)
    weights = list(models())
    audio = [f for f in sorted(files) if f.endswith(".npz")]
    cfg = home / "calibration.json"
    frozen = begin_run(
        Path.cwd(),
        home,
        inputs=[*sources(), *files, *[p for p, _ in weights]],
        outputs=[cfg],
        settings={
            "development": DEV_LOCK,
            "training": TRAIN,
            "device": device,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    predictions = batch_read(Reader(weights, device), audio)
    y = []
    for f in audio:
        with np.load(f, allow_pickle=False) as data:
            y.append(data["label"])
    truth = np.stack(y)
    chosen = {}
    for name, pred in predictions.items():
        grid = np.arange(0.05, 3.55 if name == "comb" else 1.0, 0.025)
        candidates = []
        for t in grid:
            cut = round(float(t), 4)
            score = metrics(tally(truth, voiced(pred, cut)))
            candidates.append({"cut": cut, **score})
        best = max(candidates, key=lambda x: x["pitch_f1"])
        chosen[name] = best
        print(name, best, flush=True)
    dump(cfg, {"models": {str(p): h for p, h in weights}, "methods": chosen})
    seal = frozen.seal()
    verify_run(Path.cwd(), home, seal)
    print("Calibration seal", seal)


def predict(out, device, data_seal, cut_seal):
    start = time.monotonic()
    files = verify_run(Path.cwd(), ROOT / "test", data_seal)
    verify_run(Path.cwd(), DECISION, cut_seal)
    decision = DECISION / "calibration.json"
    settings = json.loads(decision.read_text())
    weights = [(Path(k), v) for k, v in sorted(settings["models"].items())]
    audio = [f for f in sorted(files) if f.endswith(".npz")]
    paths = [out / "tracks" / Path(f).name for f in audio]
    frozen = begin_run(
        Path.cwd(),
        out,
        inputs=[*sources(), decision, *[p for p, _ in weights], *audio],
        outputs=paths,
        settings={
            "calibration": cut_seal,
            "test_audio": data_seal,
            "device": device,
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        },
    )
    (out / "tracks").mkdir()
    result = batch_read(Reader(weights, device), audio)
    for i, path in enumerate(paths):
        with path.open("xb") as file:
            np.savez_compressed(file, **{k: v[i] for k, v in result.items()})
    seal = frozen.seal()
    verify_run(Path.cwd(), out, seal)
    print("Prediction seal", seal, len(paths), "mixtures", time.monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "predict"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data")
    parser.add_argument("--calibration")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.stage == "calibrate":
        calibrate(args.out or DECISION, args.device)
    elif args.data and args.calibration:
        predict(args.out or Path("outputs/singing/first"), args.device, args.data, args.calibration)
    else:
        parser.error("Supply both data and calibration seals")


if __name__ == "__main__":
    main()
