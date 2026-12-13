"""Controlled one-at-a-time forecasts in independent, minimal working directories."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.provenance import begin_run, file_sha256, verify_run
from experiments.selfplay.front import sources
from experiments.selfplay.studio import HOME

MODEL = HOME / "model"
FIT_SEAL = "3ad148ad5406b4152f2a6ed6e0cc18c5ba7ab05282701c21fd6f1a0d08c0ecfb"
DIGEST = "95c97431d9a7a555b855485ee4215e4159562d1d0119127e102543f7d9c7a83e"
UNKNOWN = HOME / "unknown"
FIRST = Path("outputs/selfplay/first")
METHODS = (
    "single",
    "cut",
    "numeric",
    "spatial",
    "mono_features",
    "motion",
    "replace",
    "doubled",
    "one",
    "two",
    "pooled",
)


def worker_files():
    allowed = [p for p in sources() if p.suffix != ".py"]
    for folder, names in (
        ("experiments", ["__init__"]),
        ("experiments/sections", ["__init__", "trained", "views", "pool", "detect", "context"]),
        ("experiments/selfplay", ["acoustic", "head", "listener", "front", "motion", "palette"]),
        ("experiments/provenance", ["__init__", "cache", "sections"]),
        ("orchestra", ["__init__", "listen", "parts", "evidence"]),
        ("symphony", ["__init__", "score"]),
        ("scripts", ["selfplay_worker"]),
    ):
        allowed.extend(Path(folder) / (k + ".py") for k in names)
    return sorted(set(allowed))


def isolate(path, model, root):
    for src in worker_files():
        local = root / src
        local.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, local)
    shutil.copyfile(model, root / "listener.npz")
    shutil.copyfile(path, root / "take.wav")


def one(path, model, out, device, expected):
    with TemporaryDirectory(dir=HOME) as temp:
        work = Path(temp).resolve()
        isolate(path, model, work)
        if file_sha256(work / "listener.npz") != expected or file_sha256(
            work / "take.wav"
        ) != file_sha256(path):
            raise ValueError("Copied material changed")
        env = {
            k: os.environ[k]
            for k in ("PATH", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
            if k in os.environ
        }
        env.update(
            HOME=str(work),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="2",
            TMPDIR=str(work),
            CUDA_CACHE_DISABLE="1",
        )
        cmd = "import sys,runpy; sys.path.insert(0,'.'); runpy.run_module('scripts.selfplay_worker',run_name='__main__')"
        subprocess.run([sys.executable, "-I", "-c", cmd, device], cwd=work, env=env, check=True)
        with np.load(work / "result.npz", allow_pickle=False) as data:
            if set(data.files) != set(METHODS):
                raise ValueError("Incomplete controls")
        shutil.copyfile(work / "result.npz", out)


def forecast(args):
    verify_run(Path.cwd(), args.model, args.fit_seal)
    outputs = verify_run(Path.cwd(), args.audio, args.audio_seal)
    waves = sorted(Path(f) for f in outputs)
    if len(waves) != 2 or not all(p.suffix == ".wav" and p.stem == outputs[str(p)] for p in waves):
        raise ValueError("Two anonymous take hashes expected")
    model = args.model / "listener.npz"
    fitted = file_sha256(model)
    if args.model == MODEL and fitted != DIGEST:
        raise ValueError("Different adaptation model")
    frozen = begin_run(
        Path.cwd(),
        args.out,
        inputs=[
            Path(__file__),
            *worker_files(),
            model,
            *waves,
            "scripts/selfplay_grade.py",
            "experiments/selfplay/measure.py",
            "benchmarks/selfplay.md",
            "benchmarks/selfplay-decision.md",
        ],
        outputs=[args.out / (p.stem + ".npz") for p in waves],
        settings={
            "device": args.device,
            "fit_seal": args.fit_seal,
            "audio_seal": args.audio_seal,
            "methods": METHODS,
        },
    )
    for path in waves:
        one(path, model, args.out / (path.stem + ".npz"), args.device, fitted)
    seal = frozen.seal()
    verify_run(Path.cwd(), args.out, seal)
    print("Forecast seal", seal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_seal")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--fit-seal", default=FIT_SEAL)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, default=FIRST)
    parser.add_argument("--audio", type=Path, default=UNKNOWN)
    forecast(parser.parse_args())
