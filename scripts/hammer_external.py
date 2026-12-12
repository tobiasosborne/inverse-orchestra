"""Blind transfer of all twelve adaptation fits, six matched controls and three baselines."""

import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from experiments.hammer.evidence import demodulate, features, pitches
from experiments.hammer.network import Hammer, detect

from .bow_play import BANK
from .duet_data import dump, sha
from .hammer_adapt import merge
from .hammer_adapt_grade import check
from .hammer_control import CONTROL
from .hammer_fit import posterior
from .hammer_panel import DEST, ROOT, panel
from .hammer_real import RESULT
from .hammer_test import load


def models():
    synthetic = load()
    adapted = check()
    control = json.loads((CONTROL / "freeze.json").read_text())
    if sha(CONTROL / "freeze.json") != json.loads((CONTROL / "seal.json").read_text())["freeze"]:
        raise ValueError("Changed real-only control")
    fitted = {}
    for folder, decisions in [(RESULT, adapted), (CONTROL, control["fit"])]:
        for name, value in decisions.items():
            f = folder / (name + ".pt")
            if sha(f) != value["model"]:
                raise ValueError("Unmatched fit")
            net = Hammer()
            net.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            fitted[name] = net.eval(), value["thresholds"]
    return synthetic, fitted


def state():
    sources = [
        Path("benchmarks/hammer-transfer.md"),
        Path("orchestra/listen.py"),
        Path("scripts/models.sha256"),
        BANK,
        *[
            Path(f"scripts/hammer_{name}.py")
            for name in (
                "adapt",
                "adapt_grade",
                "control",
                "data",
                "external",
                "fit",
                "panel",
                "real",
                "test",
            )
        ],
        *[Path(f"experiments/hammer/{name}.py") for name in ("practice", "network", "evidence")],
        Path("scripts/external_duet.py"),
    ]
    return {
        "panel": panel(),
        "models": {
            str(p): sha(p)
            for p in (
                RESULT / "freeze.json",
                CONTROL / "freeze.json",
                RESULT.parent / "freeze.json",
            )
        },
        "source": {str(p): sha(p) for p in sources},
    }


def estimate(wav, listener, networks, hz):
    result = {}
    errors = {}
    try:
        path = ROOT / "features" / (wav.stem + ".npz")
        listener.extract(wav, path)
        with np.load(path) as f:
            if str(f["sha256"]) != wav.stem:
                raise ValueError("Wrong audio")
            native = f["base"].astype(float)
        native[:, 3] = 0
        result["native"] = np.column_stack([native[:, 0], native[:, 2], np.ones(len(native))])
    except Exception as exc:  # noqa: BLE001 - mark a failed detector before grading
        errors["native"] = repr(exc)
        native = np.empty((0, 4))
    x, rate = sf.read(wav)
    z = demodulate(x, rate, hz)
    magnitude, phase = (torch.from_numpy(features(z, coherent)) for coherent in (False, True))
    synthetic, adapted = networks
    for name, (net, t) in synthetic.items():
        try:
            result[name] = detect(posterior(net, phase if name == "complex" else magnitude), t)
        except Exception as exc:  # noqa: BLE001 - retain remaining models
            errors[name] = repr(exc)
    for name, (net, choice) in adapted.items():
        try:
            p = posterior(net, phase)
            result[name] = detect(p, choice["solo"])
            if "native" in result:
                hits = detect(p, choice["add"])
                result[name + "_add"] = merge(native, hits, 0)
            else:
                errors[name + "_add"] = "Missing native pitches"
        except Exception as exc:  # noqa: BLE001 - retain remaining models
            errors[name] = repr(exc)
            errors[name + "_add"] = repr(exc)
    for name in errors:
        result[name] = np.empty((0, 3))
    return result, errors


def run():
    from orchestra.listen import Listener

    if DEST.exists() or (ROOT / "grading").exists():
        raise FileExistsError("Preserve first predictions")
    networks = models()
    frozen = state()
    dump(DEST / "freeze.json", frozen)
    listener = Listener()
    with np.load(BANK) as bank:
        hz = pitches(dict(bank))
    files = {}
    failed = {}
    start = time.monotonic()
    for key in sorted(frozen["panel"]):
        predicted, errors = estimate(ROOT / "audio" / (key + ".wav"), listener, networks, hz)
        if errors:
            failed[key] = errors
        f = DEST / (key + ".npz")
        np.savez_compressed(f, sha256=key, **predicted)
        files[key] = sha(f)
        print(
            len(files), len(predicted), len(errors), round(time.monotonic() - start, 1), flush=True
        )
    if state() != frozen:
        raise ValueError("Changed inputs")
    dump(
        DEST / "seal.json",
        {
            "freeze": sha(DEST / "freeze.json"),
            "files": files,
            "failed": failed,
            "seconds": time.monotonic() - start,
        },
    )
    print("Predictions", sha(DEST / "seal.json"))


def verify():
    file = DEST / "freeze.json"
    frozen = json.loads(file.read_text())
    seal = json.loads((DEST / "seal.json").read_text())
    if sha(file) != seal["freeze"] or state() != frozen:
        raise ValueError("Source or input changed")
    if seal["files"] != {k: sha(DEST / (k + ".npz")) for k in frozen["panel"]}:
        raise ValueError("Estimates changed")
    return frozen["panel"]


if __name__ == "__main__":
    run()
