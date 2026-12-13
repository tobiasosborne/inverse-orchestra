"""Freeze, acquire and read one performance of an already studied composition."""

import argparse
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import soundfile as sf

from experiments.provenance import (
    FrozenRun,
    _atomic_file,
    _freeze,
    _root_path,
    begin_run,
    file_sha256,
    verify_run,
)
from symphony.movement import PRIMARY

from .anonymous_audio import execute
from .concert_read import AUDIO, CACHE, EXPECTED, OUTPUT, RANKER, roster, sources
from .movement_runtime import runtime

FILES = ("source.bin", "performance.wav", "receipt.json")
PROTOCOL = Path("benchmarks/andante-transfer.md")
SOURCE = Path("benchmarks/andante-source.json")
ACQUISITION = Path("runs/concert/andante")
FORECAST = Path("outputs/concert/andante")


def store(path, value):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with _atomic_file(path) as f:
        f.write(raw)


def inputs():
    return [
        *sources(),
        "scripts/anonymous_audio.py",
        "scripts/concert_transfer.py",
        "scripts/andante_reading_grade.py",
        "scripts/andante_audit.py",
        "scripts/andante_audit_compare.py",
        "scripts/mahler_reference_grade.py",
        "scripts/mahler_reference_mapping.py",
        PROTOCOL,
        SOURCE,
    ]


def settings(device, workers):
    return {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "readings": roster(),
        "primary": PRIMARY,
        "device": device,
        "workers": workers,
        "seed": 401,
        "mounted": sources(),
        "environment": runtime(Path.cwd(), device),
        "information": "single complete anonymous waveform",
        "reproducibility": "deterministic cuDNN where supported",
        "cache": "new empty",
    }


def plan(folder, device, workers):
    root = Path.cwd()
    if file_sha256(RANKER) != EXPECTED:
        raise ValueError("Missing or different ranker")
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    names = [str(p) for p in inputs() if Path(p).suffix in (".py", ".md", ".sha256") or p == SOURCE]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *names], stdout=subprocess.DEVNULL, check=True
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *names], check=True)
    result = begin_run(
        root,
        folder,
        inputs=inputs(),
        outputs=[folder / p for p in FILES],
        settings=settings(device, workers),
    )
    print("Pre-acquisition freeze", result.freeze_digest, flush=True)
    return result.freeze_digest


def copy_audio(source, target):
    """Preserve every decoded sample and channel, with no tag or artwork transfer."""
    with sf.SoundFile(source) as f:
        if not (8000 <= f.samplerate <= 192000 and 1 <= f.channels <= 2 and f.frames > 0):
            raise ValueError("Expected complete mono or stereo audio")
        info = {
            "rate": f.samplerate,
            "channels": f.channels,
            "frames": f.frames,
            "format": f.format,
        }
        with sf.SoundFile(
            target, "x", f.samplerate, f.channels, format="WAV", subtype="FLOAT"
        ) as out:
            for a in f.blocks(blocksize=f.samplerate * 10, always_2d=True, dtype="float32"):
                if not np.isfinite(a).all():
                    raise ValueError("Corrupt waveform")
                out.write(a)
    if sf.info(target).frames != info["frames"]:
        raise ValueError("Truncated input")
    return info


def _download(links, folder):
    errors = []
    for url in links:
        if not url.startswith("https://"):
            raise ValueError("Expected an HTTPS catalogue entry")
        with TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / "input.bin"
            try:
                with urlopen(url, timeout=120) as stream, path.open("xb") as out:
                    while True:
                        block = stream.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
                        if out.tell() > 500 * 1024**2:
                            raise ValueError("Source exceeds the local recording budget")
                    declared = stream.headers.get("Content-Length")
                    if declared is not None and path.stat().st_size != int(declared):
                        raise OSError("Truncated response")
                if sf.info(path).format.upper() not in ("FLAC", "MP3", "MPEG"):
                    raise ValueError("Unexpected source encoding")
            except (OSError, ValueError, sf.LibsndfileError) as exc:
                errors.append({"url": url, "failure": type(exc).__name__})
                print("Unavailable", url, type(exc).__name__, flush=True)
                continue
            os.link(path, folder / "source.bin")
            return url, errors
    raise OSError("None of the registered sources returned a decodable recording")


def acquire(folder, digest):
    root = Path.cwd()
    frozen = _freeze(root, folder.resolve(), digest)
    if frozen["settings"]["mounted"] != sources():
        raise ValueError("Working source list changed")
    if any((folder / name).exists() for name in (*FILES, "seal.json")):
        raise FileExistsError("Keep the first acquired recording")
    url, errors = _download(json.loads(SOURCE.read_bytes())["sources"], folder)
    source = folder / "source.bin"
    wave = folder / "performance.wav"
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "signal.wav"
        info = copy_audio(source, path)
        os.link(path, wave)
    store(
        folder / "receipt.json",
        {
            "url": url,
            "errors": errors,
            "source": file_sha256(source),
            "wave": file_sha256(wave),
            "info": info,
            "decoder": sf.__libsndfile_version__,
        },
    )
    seal = FrozenRun(root, folder.resolve(), digest).seal()
    verify_run(root, folder, seal)
    print("Acquisition seal", seal, flush=True)
    return seal


def worker(wav, predictions, workspace, config, key):
    """Metadata, prior scores and alternative recordings have no bindings."""
    if config["mounted"] != sources() or config["readings"] != roster():
        raise ValueError("Worker source list or panel changed")
    cache = workspace / "evidence"
    cache.mkdir(parents=True)
    predictions.mkdir()
    execute(
        Path.cwd(),
        config["mounted"],
        read={str(AUDIO): wav},
        write={str(OUTPUT): predictions, str(CACHE): cache},
        module="scripts.concert_read",
        args=[key, config["device"], config["workers"]],
        cuda=config["device"] == "cuda",
    )


def missing(out, config, key, reason):
    for method in config["readings"]:
        dest = out / "predictions" / method / "attempt.json"
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            store(dest, {"audio": key, "method": method, "failure": reason})


def verify(folder, seal):
    files = verify_run(Path.cwd(), folder, seal)
    cfg = json.loads((folder / "freeze.json").read_bytes())["settings"]
    if cfg["readings"] != roster() or cfg["primary"] != PRIMARY:
        raise ValueError("Unexpected concert roster")
    results = {}
    for name in cfg["readings"]:
        path = folder / "predictions" / name
        attempt = json.loads((path / "attempt.json").read_bytes())
        if attempt["audio"] != cfg["audio"] or attempt["method"] != name:
            raise ValueError("Prediction input mismatch")
        if "failure" not in attempt:
            for item in ("ledger.json", "concert.musicxml", "score.mid", "notes.csv"):
                if files[str(path / item)] != attempt["digests"][item]:
                    raise ValueError("Changed first edition")
        results[name] = attempt.get("failure", "success")
    return results


@contextmanager
def _guard(folder):
    import fcntl

    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def first(folder, seal, out, *, partial=False):
    root = Path.cwd()
    folder = _root_path(root, folder)
    files = verify_run(root, folder, seal)
    config = json.loads((folder / "freeze.json").read_bytes())["settings"]
    wav = folder / "performance.wav"
    key = files[str(wav.relative_to(root))]
    if config["mounted"] != sources() or config["readings"] != roster():
        raise ValueError("Predeclared listener changed")
    if not partial and runtime(root, config["device"]) != config["environment"]:
        raise ValueError("Installed runtime changed before inference")
    with _guard(folder):
        started = out / "started.json"
        if partial:
            tag = json.loads(started.read_bytes())
            if tag["acquisition"] != seal or (out / "seal.json").exists():
                raise ValueError("Only an interrupted run may be closed")
            prediction = FrozenRun(root, out.resolve(), tag["forecast"])
            missing(out, config, key, "Interrupted before completion")
            store(out / "workspace" / "interrupted.json", tag)
        else:
            prediction = begin_run(
                root,
                out,
                inputs=[*inputs(), folder / "seal.json", folder / "freeze.json", wav],
                outputs=[
                    started,
                    *(out / "predictions" / k / "attempt.json" for k in config["readings"]),
                ],
                output_dirs=[out / "predictions", out / "workspace"],
                settings={**config, "audio": key, "acquisition": seal},
            )
            store(started, {"acquisition": seal, "forecast": prediction.freeze_digest})
            print("Forecast freeze", prediction.freeze_digest, flush=True)
            try:
                worker(wav, out / "predictions", out / "workspace", config, key)
                if runtime(root, config["device"]) != config["environment"]:
                    raise ValueError("Installed runtime changed during inference")
            except BaseException as exc:
                missing(out, config, key, type(exc).__name__)
                raise
            store(out / "workspace" / "completed.json", {"attempts": list(config["readings"])})
        digest = prediction.seal()
        print("Forecast seal", digest, flush=True)
        print(verify(out, digest))
        return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("smoke", "plan", "acquire", "read", "seal-partial", "verify"))
    p.add_argument("--acquisition", type=Path, default=ACQUISITION)
    p.add_argument("--out", type=Path, default=FORECAST)
    p.add_argument("--digest")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--example", type=Path)
    a = p.parse_args()
    if a.step == "smoke":
        if not a.example or a.out == FORECAST:
            p.error("Supply --example and an independent fresh --out")
        a.out.mkdir(parents=True)
        cfg = {"mounted": sources(), "device": a.device, "workers": a.workers, "readings": roster()}
        worker(a.example, a.out / "predictions", a.out / "workspace", cfg, file_sha256(a.example))
    elif a.step == "plan":
        plan(a.acquisition, a.device, a.workers)
    elif not a.digest:
        p.error("Supply the preceding --digest")
    elif a.step == "acquire":
        acquire(a.acquisition, a.digest)
    elif a.step == "verify":
        print(verify(a.out, a.digest))
    else:
        first(a.acquisition, a.digest, a.out, partial=a.step == "seal-partial")


if __name__ == "__main__":
    main()
