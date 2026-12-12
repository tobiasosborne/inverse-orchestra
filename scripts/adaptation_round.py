"""Fit, seal, then predict. This module never opens a reference score."""

import argparse
import json
import resource
import subprocess
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path

from experiments.adaptation import digest, dump, fit_recording, predict

from .strings_round import fetch

PANEL = Path("benchmarks/adaptation.json")
SOURCE = Path("runs/adaptation")
AUDIO = SOURCE / "audio"
CACHE = SOURCE / "acoustic"
ROOT = Path("outputs/adaptation/round-1")
FILES = [
    Path("scripts/adaptation_round.py"),
    Path("experiments/adaptation.py"),
    Path("inverse/ensemble.py"),
    Path("scripts/models.sha256"),
    PANEL,
    Path("benchmarks/adaptation.md"),
]


def items():
    return json.loads(PANEL.read_text())["items"]


def path(entry):
    return AUDIO / Path(entry["member"]).name


def audio():
    for item in items():
        for role in ["fit", "test"]:
            fetch(item[role], path(item[role]))


def source_hashes():
    files = FILES + [
        p for folder in ("strings", "orchestra", "edition") for p in Path(folder).glob("*.py")
    ]
    return {str(p): digest(p) for p in sorted(files)}


def verify_file(f, h):
    if digest(f) != h:
        raise ValueError(f"Digest mismatch for {f}")


def check_audio(entry):
    wav = path(entry)
    verify_file(wav, entry["sha256"])
    return wav


@lru_cache(maxsize=1)
def listener():
    from orchestra.listen import Listener

    return Listener()


def usage(start):
    import torch

    return {
        "wall_s": time.perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }


def fit():
    start = time.perf_counter()
    if ROOT.exists():
        raise FileExistsError(f"Preserving {ROOT}")
    if (SOURCE / "grading").exists():
        raise FileExistsError("Grading data already available")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise RuntimeError("Commit or isolate changes first")
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    records = items()
    if len({r[p]["sha256"] for r in records for p in ("fit", "test")}) != 2 * len(records):
        raise ValueError("Repeated audio")
    protocol = {
        "source": source_hashes(),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": sys.version,
        "states": [],
    }
    dump(ROOT / "protocol.json", protocol)
    for i, r in enumerate(records):
        print("Fitting", i, flush=True)
        model = fit_recording(check_audio(r["fit"]), CACHE, listener)
        f = ROOT / "models" / f"{i}.json"
        dump(f, model)
        protocol["states"].append(digest(f))
    protocol["usage"] = usage(start)
    dump(ROOT / "calibration.json", protocol)
    print("Calibration SHA-256", digest(ROOT / "calibration.json"), flush=True)


def validate_calibration():
    protocol = json.loads((ROOT / "calibration.json").read_text())
    if source_hashes() != protocol["source"]:
        raise ValueError("Inference code or protocol changed")
    states = []
    for i, h in enumerate(protocol["states"]):
        f = ROOT / "models" / f"{i}.json"
        verify_file(f, h)
        states.append(json.loads(f.read_text()))
    if len(states) != len(items()):
        raise ValueError("Incomplete calibration")
    return states


def test():
    start = time.perf_counter()
    if (ROOT / "sealed.json").exists() or (SOURCE / "grading").exists():
        raise FileExistsError("Round closed")
    states = validate_calibration()
    subprocess.run(["sha256sum", "--quiet", "-c", "scripts/models.sha256"], check=True)
    for i, r in enumerate(items()):
        folder = ROOT / "predictions" / str(i)
        record = folder / "run.json"
        if record.exists():
            continue
        if folder.exists():
            raise FileExistsError(f"Interrupted prediction at {folder}")
        wav = check_audio(r["test"])
        print("Predicting", i, flush=True)
        try:
            result = predict(wav, CACHE, listener, states[i], states[r["other"]], folder)
        except Exception as exc:  # noqa: BLE001 - record and retain all failures in the denominator
            result = {"sha256": digest(wav), "failure": str(exc)}
            traceback.print_exc()
        dump(record, result)
        print("Saved", i, digest(record), flush=True)
    validate_calibration()
    files = {
        str(f.relative_to(ROOT)): digest(f)
        for f in (ROOT / "predictions").rglob("*")
        if f.is_file()
    }
    dump(
        ROOT / "sealed.json",
        {"files": files, "calibration": digest(ROOT / "calibration.json"), "usage": usage(start)},
    )
    print("Prediction SHA-256", digest(ROOT / "sealed.json"), flush=True)


def verify_predictions():
    states = validate_calibration()
    sealed = json.loads((ROOT / "sealed.json").read_text())
    verify_file(ROOT / "calibration.json", sealed["calibration"])
    for f, h in sealed["files"].items():
        verify_file(ROOT / f, h)
    for i, r in enumerate(items()):
        folder = ROOT / "predictions" / str(i)
        record = folder / "run.json"
        if str(record.relative_to(ROOT)) not in sealed["files"]:
            raise ValueError("Missing sealed record")
        out = json.loads(record.read_text())
        if out["sha256"] != r["test"]["sha256"] or states[i]["sha256"] != r["fit"]["sha256"]:
            raise ValueError("Mismatched audio or calibration")
        if "failure" in out:
            continue
        for mode, group in out["modes"].items():
            for arm, setting in group["arms"].items():
                assert group["candidates"] == setting["candidates"]
                verify_file(folder / mode / (arm + ".musicxml"), setting["xml"])
    return sealed


if __name__ == "__main__":
    commands = {"audio": audio, "fit": fit, "predict": test, "verify": verify_predictions}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=commands)
    commands[parser.parse_args().step]()
