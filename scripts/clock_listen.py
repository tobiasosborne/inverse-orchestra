"""Fresh ungrouped clocks from one waveform. Only prediction modules are mounted."""

import argparse
import random
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.entrance import analyze, transform
from experiments.metre_rank import Model, rank
from experiments.provenance import file_sha256
from symphony.chamber import clocks

from .live_listen import SEED, WEIGHTS, WEIGHTS_SHA, PitchOnly, dump, issue

READINGS = ("original", "entrance", "scale_only", "origin_only", "ranked")
ARTIFACTS = ("attacks", *READINGS)


def versions(d, attacks, seed):
    """Independent failure envelopes so one transform cannot lose an earlier choice."""
    yield "original", seed, {}
    try:
        options, signals, head = analyze(d, attacks, seed=seed)
        best = options[0]
    except (ValueError, ArithmeticError, IndexError) as exc:
        for name in READINGS[1:4]:
            yield name, None, {"failure": repr(exc)}
    else:
        yield (
            "entrance",
            best.clock,
            {"signals": signals, "scale": best.scale, "origin": best.origin, "reason": best.reason},
        )
        for name, args in [
            ("scale_only", (best.scale,)),
            ("origin_only", (1.0, best.origin, head)),
        ]:
            try:
                clock = transform(seed, *args)
            except (ValueError, ArithmeticError, IndexError) as exc:
                yield name, None, {"failure": repr(exc)}
            else:
                yield name, clock, {}
    try:
        if file_sha256(WEIGHTS) != WEIGHTS_SHA:
            raise ValueError("Wrong timing weights")
        predicted = rank(d, attacks, seed=seed, model=Model.load(WEIGHTS), limit=1)
        if not predicted:
            raise ValueError("No complete ranked clock")
    except (ValueError, ArithmeticError, IndexError) as exc:
        yield "ranked", None, {"failure": repr(exc)}
    else:
        yield "ranked", predicted[0].clock, {}


def failed(dest, reason):
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / "attacks.json"
    if not file.exists():
        dump(file, {"attacks": [], "failure": reason})
    digest = file_sha256(file)
    for name in READINGS:
        record = dest / (name + ".json")
        if not record.exists():
            dump(record, {"attacks_sha256": digest, "failure": reason})


def process(wav, dest, digest, device):
    if any(dest.iterdir()) or file_sha256(wav) != digest:
        raise ValueError("Existing output or mismatched waveform")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if Path("weights/dettato-grouper").exists():
        raise ValueError("The clock comparison excludes instrument grouping")
    d, attacks, metadata = PitchOnly(device)(wav, digest, None)
    if file_sha256(wav) != digest:
        raise ValueError("Waveform changed during listening")
    file = dest / "attacks.json"
    dump(file, {"audio": digest, "attacks": [asdict(a) for a in attacks], "measurement": metadata})
    signature = file_sha256(file)
    evidence = {"beat": d["beat"], "env": d["env"]}
    with (dest / "signals.npz").open("xb") as f:
        np.savez_compressed(f, **evidence)
    seed = clocks(d, "chamber")[0]
    for name, clock, diagnostics in versions(evidence, attacks, seed):
        try:
            if clock is None:
                raise ValueError(diagnostics["failure"])
            issue(dest, name, attacks, signature, clock, diagnostics)
        except Exception as exc:  # noqa: BLE001 - all arms, including failed exports, count
            traceback.print_exc()
            dump(dest / (name + ".json"), {"attacks_sha256": signature, "failure": repr(exc)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("digest")
    p.add_argument("device", choices=("cpu", "cuda"))
    args = p.parse_args()
    process(Path("audio.wav"), Path("results"), args.digest, args.device)
