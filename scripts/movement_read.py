"""Issue all readings from one anonymous PCM recording and a frozen local listener."""

import argparse
import gzip
import json
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from experiments.denomination import DEFAULT as UNIT
from experiments.orchestral_evidence import dependencies, listen
from experiments.provenance import file_sha256
from experiments.sections.views import VIEWS, Views
from symphony.movement import PRIMARY, READINGS, Movement
from symphony.transcribe import RANKER

from .classical_gate import record_write, verify_freeze
from .classical_issue import issue
from .movement_runtime import runtime

WAVE = Path("runs/classical/input/audio.wav")
LOCK = Path("runs/classical/model-freeze.json")
OUTPUT = Path("outputs/classical")
CACHE = Path("runs/sections/acoustic")


def dump(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, sort_keys=True, allow_nan=False, default=lambda v: v.item())
        stream.write("\n")


def sources():
    """Only dependencies of the listener, score reader and issuing scripts.

    View files do not exist yet. They are produced within the isolated
    session and hashed in the evidence report attached to the primary arm.
    """
    paths = {p for p in dependencies(Views(), "0" * 64) if p.parent != CACHE}
    paths.update((UNIT, RANKER))
    for name in (
        "experiments/__init__",
        "experiments/chamber/__init__",
        "experiments/chamber/length",
        "experiments/duet/__init__",
        "experiments/duet/pulse",
        "experiments/duet/score",
        "experiments/quartet/__init__",
        "experiments/quartet/clock",
        "orchestra/__init__",
        "orchestra/notation",
        "orchestra/pulse",
        "symphony/__init__",
        "symphony/score",
        "symphony/quantize",
        "symphony/placement",
        "symphony/desks",
        "symphony/movement",
        "symphony/transcribe",
        "scripts/classical_issue",
        "scripts/classical_gate",
        "scripts/movement_isolate",
        "scripts/movement_runtime",
        "scripts/movement_read",
    ):
        paths.add(Path(name + ".py"))
    for package in (
        "experiments/chamber_meter",
        "experiments/longform",
        "experiments/denomination",
        "experiments/values",
        "experiments/conductor",
        "experiments/metre",
        "symphony/engraving",
        "symphony/expression",
    ):
        paths.update(Path(package).glob("*.py"))
    return sorted(map(str, paths))


def plan(device, workers):
    return {
        "inputs": sources(),
        "variants": {name: str(OUTPUT / name) for name in READINGS},
        "settings": {
            "device": device,
            "workers": workers,
            "information_budget": "audio-only",
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "primary_variant": PRIMARY,
            "window_seconds": 36,
            "seed": 401,
            "randomness": "fixed-seeds-cuda-best-effort",
            "runtime": runtime(Path.cwd(), device),
            "tuning": "neutral",
            "readings": {name: asdict(r) for name, r in READINGS.items()},
        },
    }


def analyze(wav, cache, *, device="cuda", workers=4):
    import torch

    from orchestra.listen import Listener

    random.seed(401)
    np.random.seed(401)
    torch.manual_seed(401)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    key = file_sha256(wav)
    start = time.monotonic()
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    if any(not cache.path(v, key).exists() for v in VIEWS):
        net = Listener(device)
        if cache.observe(wav, net) != key:
            raise ValueError("Anonymous audio changed when extracting views")
        del net
        if device == "cuda":
            torch.cuda.empty_cache()
    torch.set_num_threads(workers)
    blocks = [cache.load(v, key) for v in VIEWS]
    acoustic = time.monotonic()
    evidence = listen(blocks, wav, cache=cache)
    elapsed = time.monotonic()
    evidence.audit["runtime"] = {
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "cuda": torch.version.cuda,
        "listener_seconds": acoustic - start,
        "evidence_seconds": elapsed - acoustic,
        "workers": workers,
    }
    return Movement(blocks[0], evidence)


def write_audit(data, path):
    with path.open("xb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as stream:
        stream.write(
            json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        )


def run(signature, audio_hash):
    root = Path.cwd()
    spec = verify_freeze(root, str(LOCK), signature)
    cfg = spec["settings"]
    if cfg["seed"] != 401 or cfg["window_seconds"] != 36 or cfg["tuning"] != "neutral":
        raise ValueError("Mismatched audio settings")
    if spec["variants"] != {k: str(OUTPUT / k) for k in READINGS} or cfg["readings"] != {
        k: asdict(v) for k, v in READINGS.items()
    }:
        raise ValueError("Different movement readings")
    if audio_hash != file_sha256(WAVE) or cfg["primary_variant"] != PRIMARY:
        raise ValueError("Wrong audio or primary variant")
    if any(Path(p).exists() for p in spec["variants"].values()):
        raise FileExistsError("Preserve the first attempt at each reading")
    if any(CACHE.rglob("*.npz")):
        raise FileExistsError("First inference requires an empty acoustic cache")
    first = time.monotonic()
    try:
        movement = analyze(WAVE, Views(), device=cfg["device"], workers=cfg["workers"])
        failure = None
    except Exception as e:  # noqa: BLE001 - preserve every predeclared failure
        movement = None
        failure = repr(e)
    print("Proposals", round(time.monotonic() - first, 2), failure, flush=True)

    def build(key):
        if movement is None:
            raise ValueError(f"Acoustic extraction failed: {failure}")
        dest = OUTPUT / key
        if key == PRIMARY:
            write_audit(movement.evidence.audit, dest / "evidence.json.gz")
        draft = movement.draft(key)
        dump(dest / "analysis.json", draft.report)
        if key == PRIMARY:
            dump(dest / "unit-priors.json", movement.conventions())
        return draft.score

    for key in READINGS:
        started = time.monotonic()
        result = issue(
            root, str(LOCK), signature, str(WAVE), audio_hash, key, lambda name=key: build(name)
        )
        print(
            key,
            result["status"],
            round(time.monotonic() - started, 2),
            result["attempt_sha256"],
            flush=True,
        )
    verify_freeze(root, str(LOCK), signature)
    print("Completed", round(time.monotonic() - first, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    command = p.add_subparsers(dest="command", required=True)
    make = command.add_parser("plan")
    make.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    make.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    make.add_argument("--out", type=Path, required=True)
    infer = command.add_parser("infer")
    infer.add_argument("freeze")
    infer.add_argument("audio")
    args = p.parse_args()
    if args.command == "plan":
        args.out.parent.mkdir(exist_ok=True, parents=True)
        print(record_write(args.out, plan(args.device, args.workers)))
    else:
        run(args.freeze, args.audio)
