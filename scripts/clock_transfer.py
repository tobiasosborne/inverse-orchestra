"""Sealed work-level transfer for a frozen family of single-waveform clock readers."""

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from experiments.provenance import FrozenRun, _freeze, begin_run, file_sha256, verify_run
from symphony.score import Score

from .anonymous_audio import execute
from .clock_catalogue import STUDY, get
from .clock_listen import ARTIFACTS, READINGS, failed
from .live_acquire import GRADE_SOURCES, _arm_record, _fetch, _mirror
from .live_listen import SEED, dump
from .live_round import _exclusive, sources
from .movement_runtime import runtime

OUT = Path("outputs/clock-transfer/first")
PROTOCOL = Path("benchmarks/clock-transfer.md")
HOST = (
    "anonymous_audio",
    "clock_catalogue",
    "clock_transfer",
    "clock_grade",
    "live_round",
    "live_catalogue",
    "movement_runtime",
    "chamber_data",
    "duet_data",
    "fetch",
)


def panel():
    study = json.loads(STUDY.read_bytes())
    if len(study["recordings"]) != 21 or len({r["work"] for r in study["recordings"]}) != 8:
        raise ValueError("Different movement set")
    return study


def mounts():
    worker = {
        *sources("ungrouped"),
        Path("scripts/clock_listen.py"),
        *Path("experiments/entrance").glob("*.py"),
    }
    return sorted(map(str, worker))


def all_inputs():
    return sorted(
        {
            *mounts(),
            *map(str, GRADE_SOURCES),
            str(PROTOCOL),
            str(STUDY),
            *(f"scripts/{f}.py" for f in HOST),
        }
    )


def reserve(out, device):
    if get() != panel():
        raise ValueError("Published metadata differs from the intended selection")
    files = all_inputs()
    tracked = [p for p in files if p.endswith(".py") or p.startswith("benchmarks/")]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *tracked], check=True, stdout=subprocess.DEVNULL
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *tracked], check=True)
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    keys = [r["audio"]["sha256"] for r in panel()["recordings"]]
    state = begin_run(
        Path.cwd(),
        out,
        inputs=files,
        settings={
            "program": "clock-transfer/1",
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "device": device,
            "seed": SEED,
            "deterministic": "cuDNN best effort",
            "runtime": runtime(Path.cwd(), device),
            "files": mounts(),
            "methods": list(READINGS),
            "primary": "entrance",
            "metric": "elapsed_pitch_onset",
            "controls": "same fixed ungrouped acoustic ledger",
        },
        outputs=[
            out / "started.json",
            *(out / "audio" / (h + ".wav") for h in keys),
            *(out / "predictions" / h / (k + ".json") for h in keys for k in ARTIFACTS),
        ],
        output_dirs=[out / "predictions"],
    )
    print("Freeze", state.freeze_digest, flush=True)
    return state.freeze_digest


def verify_plan(out, digest):
    cfg = _freeze(Path.cwd(), out.resolve(), digest)
    if (
        cfg["settings"]["files"] != mounts()
        or sorted(cfg["inputs"]) != all_inputs()
        or cfg["settings"]["methods"] != list(READINGS)
        or cfg["settings"]["program"] != "clock-transfer/1"
    ):
        raise ValueError("Input manifest differs from frozen declaration")
    return cfg["settings"]


def verify(out, seal):
    from .live_grader import read_attacks

    artifacts = verify_run(Path.cwd(), out, seal)
    spec = json.loads((out / "seal.json").read_bytes())
    verify_plan(out, spec["freeze"])
    counts = {k: 0 for k in READINGS}
    for r in panel()["recordings"]:
        key = r["audio"]["sha256"]
        if artifacts[str(out / "audio" / (key + ".wav"))] != key:
            raise ValueError("Missing or different recording")
        folder = out / "predictions" / key
        rows = read_attacks(folder / "attacks.json")
        if len({a.chair for a in rows}) > 1:
            raise ValueError("Instrument grouping is outside this study")
        fixed = artifacts[str(folder / "attacks.json")]
        for name in READINGS:
            card = _arm_record(
                (folder / (name + ".json")).resolve(), fixed, artifacts, Path.cwd(), "ungrouped"
            )
            if card.get("failure"):
                counts[name] += 1
                continue
            if card["musicxml"] != f"{name}/concert.musicxml":
                raise ValueError("A reading used another export")
            ledger = folder / name / "ledger.json"
            if (
                Score.load(ledger).attacks != rows
                or file_sha256(ledger) != card["receipt"]["digests"]["ledger.json"]
            ):
                raise ValueError("A reader changed an attack")
    return counts


def acquire(out, digest, kind):
    study = panel()
    if kind == "audio":
        verify_plan(out, digest)
        if (out / "started.json").exists():
            raise FileExistsError("Keep the first input files")
    elif kind == "labels":
        print("Verified", verify(out, digest), flush=True)
    else:
        raise ValueError("Only declared audio or annotations allowed")

    def fetch(row):
        spec = row[kind]
        path = (
            out / "audio" / (spec["sha256"] + ".wav")
            if kind == "audio"
            else out / "grading" / (row["id"] + ".csv")
        )
        _fetch(_mirror(study, spec["path"]), path, spec)
        if kind == "audio":
            header = sf.info(path)
            if header.samplerate != 44100 or abs(header.duration - row["seconds"]) > 3:
                raise ValueError("Unexpected MusicNet recording geometry")
        return file_sha256(path)

    with ThreadPoolExecutor(4) as pool:
        for i, item in enumerate(pool.map(fetch, study["recordings"]), 1):
            print(kind, i, item, flush=True)


def worker(wav, key, dest, files, device):
    dest.mkdir(parents=True)
    execute(
        Path.cwd(),
        files,
        read={"audio.wav": wav},
        write={"results": dest},
        module="scripts.clock_listen",
        args=[key, device],
        cuda=device == "cuda",
    )
    if any(not (dest / (k + ".json")).is_file() for k in ARTIFACTS):
        raise ValueError("Missing reading")


def predict(out, digest, *, partial=False):
    cfg = verify_plan(out, digest)
    device = cfg["device"]
    keys = sorted(r["audio"]["sha256"] for r in panel()["recordings"])
    files = {h: out / "audio" / (h + ".wav") for h in keys}
    if any(file_sha256(p) != h for h, p in files.items()):
        raise ValueError("Unverified audio")
    results = out / "predictions"
    with _exclusive(out):
        start = out / "started.json"
        if partial:
            if (
                not start.exists()
                or json.loads(start.read_bytes())["freeze"] != digest
                or (out / "seal.json").exists()
            ):
                raise ValueError("Only an interrupted run can be closed")
            for h in keys:
                failed(results / h, "Interrupted job")
            dump(results / "interruption.json", {"freeze": digest})
        else:
            if start.exists() or results.exists():
                raise FileExistsError("No retries after inference")
            if runtime(Path.cwd(), device) != cfg["runtime"]:
                raise ValueError("Changed Python environment")
            dump(start, {"freeze": digest})
            for h, path in files.items():
                now = time.monotonic()
                try:
                    worker(path, h, results / h, cfg["files"], device)
                except subprocess.CalledProcessError as exc:
                    failed(results / h, f"Worker exited with code {exc.returncode}")
                print(h[:10], round(time.monotonic() - now, 1), flush=True)
            if runtime(Path.cwd(), device) != cfg["runtime"]:
                raise ValueError("Environment changed during inference")
        seal = FrozenRun(Path.cwd(), out.resolve(), digest).seal()
        print("Forecast seal", seal, flush=True)
        print("Failures", verify(out, seal))
        return seal


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("smoke", "freeze", "audio", "predict", "seal-partial", "verify", "labels")
    )
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--digest")
    p.add_argument("--example", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.stage == "smoke":
        if not a.example or a.out == OUT:
            p.error("Supply --example and separate --out")
        worker(a.example, file_sha256(a.example), a.out, mounts(), a.device)
    elif a.stage == "freeze":
        reserve(a.out, a.device)
    elif not a.digest:
        p.error("Supply the preceding --digest")
    elif a.stage in ("audio", "labels"):
        acquire(a.out, a.digest, a.stage)
    elif a.stage == "verify":
        print(verify(a.out, a.digest))
    else:
        predict(a.out, a.digest, partial=a.stage == "seal-partial")
