"""Freeze all chamber readings on anonymous audio before releasing any test labels."""

import argparse
import json
import multiprocessing as mp
import re
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from experiments.chamber.listening import PASSES, Listening
from experiments.chamber.model import load
from experiments.chamber.trajectory import chairs
from experiments.provenance import begin_run, file_sha256, verify_run
from symphony.chamber import (
    BANK,
    DIGEST,
    INVENTORIES,
    MODEL,
    READINGS,
    clock_summary,
    clocks,
    observe,
    write_attacks,
)
from symphony.transcribe import edition

from .duet_data import dump

HOME = Path("runs/chamber")
DEV = HOME / "dev.json"
TEST = HOME / "test.json"
FOLDS = HOME / "folds"
RESULT = Path("outputs/chamber/first")
FORMAT = "chamber-transfer/1"


def inputs(dev):
    path = DEV if dev else TEST
    expected = (
        "8488af12f7da916b5e254dc4cf23ff90425b870f20f8aaaa95ecf826c9999e90"
        if dev
        else "ccd8f0efa450d85f40beb6a83a3f90b49f5a93e7b7f95fb67e6312cc86289c98"
    )
    if file_sha256(path) != expected:
        raise ValueError("Anonymous roster panel mismatch")
    panel = json.loads(path.read_text())
    if not isinstance(panel, dict) or len(panel) != (10 if dev else 24):
        raise ValueError("Incomplete panel")
    for h, roster in panel.items():
        if not re.fullmatch(r"[a-f0-9]{64}", h) or not isinstance(roster, list):
            raise ValueError("Expected anonymous inputs only")
        chairs(roster)
        if sorted(roster) != roster or file_sha256(wave(h)) != h:
            raise ValueError("Unordered roster or waveform changed")
    if dev:
        weights = json.loads((FOLDS / "models.json").read_text())
        if set(weights) != set(panel):
            raise ValueError("Each development mixture needs its own omitted-work model")
        models = {h: (FOLDS / p, s) for h, (p, s) in weights.items()}
    else:
        if (HOME / "grading").exists():
            raise FileExistsError("Grading material is already present")
        models = {h: (MODEL, DIGEST) for h in panel}
    for model, digest in set(models.values()):
        if file_sha256(model) != digest:
            raise ValueError("Unverified chamber model")
    return panel, models


def wave(key):
    return HOME / "audio" / (key + ".wav")


def sources(dev):
    model_list = Path("scripts/models.sha256")
    inputs = [
        DEV if dev else TEST,
        Path(__file__),
        Path("scripts/duet_data.py"),
        "benchmarks/chamber-transfer.md",
        "benchmarks/chamber-decision.md",
        "symphony/score.py",
        "symphony/placement.py",
        "symphony/desks.py",
        "symphony/quantize.py",
        "symphony/transcribe.py",
        "symphony/chamber.py",
        "experiments/duet/pulse.py",
        "experiments/duet/score.py",
        "experiments/quartet/clock.py",
        "orchestra/listen.py",
        "orchestra/parts.py",
        "orchestra/evidence.py",
        "orchestra/notation.py",
        "orchestra/pulse.py",
        model_list,
        BANK,
    ]
    if dev:
        inputs.append(FOLDS / "models.json")
    inputs.extend(s.split(maxsplit=1)[1] for s in model_list.read_text().splitlines() if s)
    for folder in (
        "chamber",
        "chamber_meter",
        "conductor",
        "metre",
        "sections",
        "values",
        "library",
        "beating",
        "portfolio",
        "provenance",
        "resonance",
    ):
        inputs.extend(sorted(Path("experiments", folder).glob("*.py")))
    for folder in ("engraving", "expression"):
        inputs.extend(sorted(Path("symphony", folder).glob("*.py")))
    return inputs


def notation(d, events, destination):
    """Each export is an independent attempt. Preserve all successful listening results."""
    cache = {}
    summary = {}
    for meter in ("chamber", "conductor"):
        try:
            options = clocks(d, meter)
            cache[meter] = options[0]
            summary[meter] = clock_summary(options)
        except Exception as e:  # noqa: BLE001 - preserve the failed attempt in the signed panel
            summary[meter] = {"failure": repr(e)}
    results = {}
    for k, item in READINGS.items():
        if item.assignment not in events or item.meter not in cache:
            results[k] = {"failure": "Missing acoustic reading or score clock"}
            continue
        try:
            score, report = write_attacks(
                events[item.assignment], cache[item.meter], duration=item.duration
            )
            results[k] = edition(score, destination / k) | {"placement": report}
        except Exception as e:  # noqa: BLE001 - preserve the failed attempt in the signed panel
            results[k] = {"failure": repr(e)}
    return summary, results


def predict(job):
    key, roster, model, digest, dest, issue = job
    dest.mkdir(parents=True)
    t = time.monotonic()
    report = {"audio": key, "model": digest, "failures": {}, "inventories": {}}
    if issue is not None:
        report["failures"]["observations"] = issue
    else:
        try:
            listener = Listening()
            d = observe(listener, wave(key), key)
            reader = load(model, digest)
            report["seconds"] = len(d["env"]) / 50
            report["candidates"] = len(d["notes"])
            report["evidence"] = file_sha256(listener.bank.path(listener.bank.key(wave(key))))
        except Exception as e:  # noqa: BLE001 - preserve the failed attempt in the signed panel
            report["failures"]["observations"] = repr(e)
    events = {}
    if not report["failures"]:
        # Compute both audio-only choices before passing a roster to the line reader.
        for method in ("audio", "audio_native"):
            try:
                events[method], report["inventories"][method] = reader.anonymous(
                    d, use_portfolio=method == "audio"
                )
            except Exception as e:  # noqa: BLE001 - preserve the failed attempt in the signed panel
                report["failures"][method] = repr(e)
        try:
            for name, attacks in reader.proposals(d, chairs(roster)):
                events[name] = attacks
        except Exception as e:  # noqa: BLE001 - preserve the failed attempt in the signed panel
            report["failures"]["roster"] = repr(e)
        report["clocks"], report["scores"] = notation(d, events, dest)
    else:
        report["scores"] = {k: {"failure": "No acoustic evidence"} for k in READINGS}
    for method in INVENTORIES:
        if method not in events:
            report["failures"].setdefault(method, "No predicted attacks")
    dump(dest / "events.json", {k: [asdict(a) for a in v] for k, v in events.items()})
    dump(dest / "attempt.json", report)
    failures = len(report["failures"]) + sum("failure" in s for s in report["scores"].values())
    return key, round(time.monotonic() - t, 2), failures


def verify(out, seal, *, archived=False):
    if archived:
        from experiments.provenance.history import verify_history

        verify_history(Path.cwd(), out, seal)
    else:
        verify_run(Path.cwd(), out, seal)
    params = json.loads((out / "freeze.json").read_text())["settings"]
    if params.get("format") != FORMAT or params.get("readings") != {
        k: asdict(v) for k, v in READINGS.items()
    }:
        raise ValueError("Unexpected chamber protocol")
    for key in params["audio"]:
        root = out / "predictions" / key
        record = json.loads((root / "attempt.json").read_text())
        rows = json.loads((root / "events.json").read_text())
        if record["audio"] != key or set(rows) != {
            m for m in INVENTORIES if m not in record["failures"]
        }:
            raise ValueError("Incomplete acoustic results")
        if set(record["scores"]) != set(READINGS):
            raise ValueError("Incomplete comparison")
        for arm, item in record["scores"].items():
            if "failure" not in item:
                files = {
                    f: file_sha256(root / arm / f)
                    for f in ("ledger.json", "concert.musicxml", "score.mid", "notes.csv")
                }
                if item["digests"] != files:
                    raise ValueError("Edition digests changed")
    return params


def run(out, dev, device, workers):
    if not dev and device != "cuda":
        raise ValueError("The frozen chamber transfer uses the GPU listener")
    if out.exists() or (not dev and RESULT.exists()):
        raise FileExistsError("Keep the original predictions")
    if not dev and out != RESULT:
        raise ValueError("Use the designated test output")
    panel, models = inputs(dev)
    root = out / "predictions"
    files = sources(dev) + [wave(k) for k in panel] + [p for p, _ in models.values()]
    settings = {
        "format": FORMAT,
        "development": dev,
        "audio": sorted(panel),
        "device": device,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "software": {
            pkg: version(pkg)
            for pkg in ("numpy", "scipy", "soxr", "torch", "dettato", "beat-this", "soundfile")
        },
        "readings": {k: asdict(v) for k, v in READINGS.items()},
    }
    process = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        settings=settings,
        outputs=[root / k / name for k in panel for name in ("attempt.json", "events.json")],
        output_dirs=[root],
    )
    print("Input freeze", process.freeze_digest, flush=True)
    first = time.monotonic()
    views = Listening().views
    listener = None
    jobs = []
    if not dev:
        subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    for i, k in enumerate(sorted(panel), 1):
        error = None
        try:
            if dev:
                for v in PASSES:
                    views.load(v, k)
            else:
                from orchestra.listen import Listener

                if listener is None:
                    listener = Listener(device)
                if views.observe(wave(k), listener) != k:
                    raise ValueError("Changed audio")
        except Exception as e:  # noqa: BLE001 - preserve the failed attempt in the signed panel
            error = repr(e)
        print("Observed", i, k[:8], round(time.monotonic() - first, 2), error, flush=True)
        jobs.append((k, panel[k], *models[k], root / k, error))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for i, row in enumerate(pool.map(predict, jobs), 1):
            print("Issued", i, *row, flush=True)
    signature = process.seal()
    print("Signed", signature, flush=True)
    verify(out, signature)
    print("Prediction seal", signature, "seconds", round(time.monotonic() - first, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    args = p.parse_args()
    run(
        args.out or (Path("outputs/chamber/development") if args.dev else RESULT),
        args.dev,
        args.device,
        args.workers,
    )
