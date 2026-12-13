"""Run an immutable live-chamber trial, with a separate offline process per take and mode."""

import argparse
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import FrozenRun, _freeze, _root_path, file_sha256
from symphony.chamber import BANK, DIGEST, MODEL

from .anonymous_audio import execute
from .live_acquire import ARMS, MODES, acquire_audio, freeze, inventory, prediction_records
from .live_listen import SEED, WEIGHTS, WEIGHTS_SHA, dump, fail_remaining
from .movement_runtime import runtime

RUN = Path("outputs/chamber-live/first")
PACKAGE = "scripts.live_listen"
CACHE = ("runs/sections/acoustic", "runs/chamber/evidence")


def sources(mode):
    """No dataset catalogue, old benchmark metadata or references in any reader."""
    if mode not in MODES:
        raise ValueError("Unknown observation mode")
    manifest = Path("scripts/models.sha256")
    files = {
        Path(p + ".py")
        for p in (
            "scripts/live_listen",
            "experiments/__init__",
            "experiments/duet/__init__",
            "experiments/duet/pulse",
            "experiments/duet/score",
            "experiments/quartet/__init__",
            "experiments/quartet/clock",
            "symphony/__init__",
            "symphony/score",
            "symphony/quantize",
            "symphony/placement",
            "symphony/desks",
            "symphony/chamber",
            "symphony/transcribe",
            "orchestra/__init__",
            "orchestra/listen",
            "orchestra/parts",
            "orchestra/evidence",
            "orchestra/notation",
            "orchestra/pulse",
        )
    }
    for name in (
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
        "metre_rank",
    ):
        files.update(Path("experiments", name).glob("*.py"))
    for name in ("engraving", "expression"):
        files.update(Path("symphony", name).glob("*.py"))
    files.add(WEIGHTS)
    if mode != "ungrouped":
        files.update((BANK, MODEL, manifest))
    for line in manifest.read_text().splitlines():
        _, file = line.split()
        if mode != "ungrouped" or file.startswith(
            ("weights/dettato/", "weights/dettato-evidence/", "weights/final0.")
        ):
            files.add(Path(file))
    return sorted(files)


def plan():
    return sorted(
        {
            *sources("ungrouped"),
            *sources("withheld"),
            *sources("supplied"),
            Path(__file__).relative_to(Path.cwd()),
            *(
                Path(f"scripts/{k}.py")
                for k in (
                    "live_grade",
                    "live_grader",
                    "live_midi",
                    "beethoven_grade",
                    "chamber_metrics",
                    "chamber_reference",
                    "chamber_data",
                    "duet_data",
                    "fetch",
                    "anonymous_audio",
                    "movement_runtime",
                )
            ),
        }
    )


def settings(device):
    return {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "clock_weight": WEIGHTS_SHA,
        "reader_weight": DIGEST,
        "device": device,
        "seed": SEED,
        "runtime": runtime(Path.cwd(), device),
        "primary": "ungrouped/elapsed_pitch_span",
        "quantization": "phrase",
        "timing": "ungrouped full waveform, instrument arms retain original listener windows",
        "detector_batch": 6 if device == "cuda" else 2,
        "cudnn": "deterministic best effort",
        "ranker": "highest ranked clock with original as seed",
        "failure": "zero, never select another reading",
        "isolation": "one audio, one roster mode, no network",
    }


def reserve(out, device):
    if file_sha256(WEIGHTS) != WEIGHTS_SHA or file_sha256(MODEL) != DIGEST:
        raise ValueError("An acoustic or clock model has changed")
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    names = [str(p) for p in plan() if p.suffix not in (".npz", ".ckpt", ".safetensors", ".json")]
    names.extend(
        [
            "scripts/live_acquire.py",
            "benchmarks/chamber-live.md",
            "benchmarks/chamber-live-sources.json",
        ]
    )
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *names], check=True, stdout=subprocess.DEVNULL
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *names], check=True)
    return freeze(Path.cwd(), out, plan(), settings(device)).freeze_digest


def read_one(root, audio, mode, roster, folder, cache, device):
    key = file_sha256(audio)
    if folder.exists() or (mode == "supplied") != (roster is not None):
        raise ValueError("Unknown input regime or repeated reading")
    folder.mkdir(parents=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        item = Path(tmp) / "panel.json"
        dump(item, {key: roster})
        read = {f"audio/{key}.wav": audio, "panel.json": item}
        write = {f"results/{key}": folder}
        for name in CACHE:
            if mode == "withheld":
                (cache / name).mkdir(parents=True)
                write[name] = cache / name
            elif mode == "supplied":
                read[name] = cache / name
        execute(root, sources(mode), read=read, write=write, module=PACKAGE, args=[mode, device])
    if file_sha256(audio) != key:
        raise ValueError("Input changed during listening")
    if any(not (folder / f"{f}.json").is_file() for f in ("attacks", *ARMS)):
        raise ValueError("Worker did not publish every reading")


def examine(result):
    totals = {mode: 0 for mode in MODES}
    for modes in result.values():
        for mode, arms in modes.items():
            totals[mode] += sum("failure" in r for r in arms.values())
    return totals


def process(root, run, freeze_digest):
    root = root.resolve(strict=True)
    folder = _root_path(root, run)
    if any((folder / f).exists() for f in ("started.json", "seal.json", "predictions", "grading")):
        raise FileExistsError("Preserve the first readings and their inputs")
    spec = _freeze(root, folder, freeze_digest)
    cfg = spec["settings"]
    if tuple(cfg["arms"]) != ARMS or tuple(cfg["roster_modes"]) != MODES:
        raise ValueError("Panel order differs from frozen declaration")
    panel = inventory(root)
    keys = sorted(r["audio"]["sha256"] for r in panel["recordings"])
    predictions = folder / "predictions"
    device = cfg["device"]
    dump(folder / "started.json", {"freeze": freeze_digest, "modes": list(MODES)})
    try:
        if runtime(root, device) != cfg["runtime"]:
            raise ValueError("Installed runtime changed")
        for mode in MODES:
            choices = json.loads((folder / "inputs" / (mode + ".json")).read_bytes())
            expected = panel["unordered_roster"] if mode == "supplied" else None
            if choices != {key: expected for key in keys}:
                raise ValueError("Unexpected information in an input panel")
            for key in keys:
                audio = folder / "inputs/audio" / (key + ".wav")
                if file_sha256(audio) != key:
                    raise ValueError("Recording checksum changed")
                out = predictions / key / mode
                start = time.monotonic()
                read_one(
                    root, audio, mode, choices[key], out, predictions / key / "associated", device
                )
                print("Completed", mode, key[:9], round(time.monotonic() - start, 1), flush=True)
        if runtime(root, device) != cfg["runtime"]:
            raise ValueError("Environment changed during inference")
    except BaseException as exc:
        for key in keys:
            for mode in MODES:
                out = predictions / key / mode
                out.mkdir(exist_ok=True, parents=True)
                fail_remaining(out, "Interrupted: " + type(exc).__name__)
        raise
    finally:
        if predictions.is_dir():
            seal = FrozenRun(root, folder, freeze_digest).seal()
            print("Forecast seal", seal, flush=True)
    result = prediction_records(root, folder, seal)
    print("Failures", examine(result))
    return seal


def smoke(wav, out, device):
    """Run all six reads on a local example before the freeze."""
    from .beethoven_grade import read_musicxml

    out.mkdir(parents=True)
    for mode in MODES:
        folder = out / mode
        roster = [0, 1, 2, 3, 4] if mode == "supplied" else None
        read_one(Path.cwd(), wav, mode, roster, folder, out / "associated", device)
        for arm in ARMS:
            row = json.loads((folder / f"{arm}.json").read_bytes())
            if row.get("failure"):
                raise RuntimeError(row["failure"])
            score = read_musicxml(folder / row["musicxml"], row["part_map"], concert_pitch=True)
            print("Export", mode, arm, len(score.parts), row["receipt"]["written"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("smoke", "freeze", "acquire", "read", "verify"))
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--digest", help="Independent SHA-256 from the preceding publish step")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--example", type=Path)
    p = parser.parse_args()
    if p.step == "smoke":
        if not p.example or p.out == RUN:
            parser.error("Choose --example and a separate fresh --out location")
        smoke(p.example, p.out, p.device)
    elif p.step == "freeze":
        print("Freeze", reserve(p.out, p.device))
    elif not p.digest:
        parser.error("Supply --digest")
    elif p.step == "acquire":
        acquire_audio(Path.cwd(), p.out, p.digest)
    elif p.step == "read":
        process(Path.cwd(), p.out, p.digest)
    else:
        print("Failures", examine(prediction_records(Path.cwd(), p.out, p.digest)))


if __name__ == "__main__":
    main()
