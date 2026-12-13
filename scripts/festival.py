"""Plan before download, acquire, and run a single anonymous full-movement forecast."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf

from experiments.provenance import FrozenRun, _freeze, begin_run, file_sha256, verify_run

from .anonymous_audio import execute
from .concert_transfer import _download, _guard, copy_audio, missing, store
from .festival_listen import ARMS, AUDIO, CACHE, OUTPUT, PRIMARY
from .movement_read import sources
from .movement_runtime import runtime

PROTOCOL = Path("benchmarks/festival.md")
CATALOGUE = Path("benchmarks/festival-sources.json")
ARTIFACTS = ("source.bin", "performance.wav", "receipt.json")


def tracks():
    return {entry["id"]: entry for entry in json.loads(CATALOGUE.read_bytes())["tracks"]}


def mounted():
    files = set(sources()) | {"scripts/festival_listen.py"}
    for module in ("phase_grid", "subdivision"):
        files.update(str(f) for f in (Path("experiments") / module).glob("*.py"))
    return sorted(files)


def chorus(track):
    if track == 5:
        from . import festival_choir

        return sorted(map(str, festival_choir.sources())), list(
            map(str, festival_choir.host_sources())
        )
    return [], []


def inputs(track):
    worker, host = chorus(track)
    return sorted(
        {
            *mounted(),
            *worker,
            *host,
            str(PROTOCOL),
            str(CATALOGUE),
            "scripts/festival.py",
            "scripts/concert_transfer.py",
            "scripts/anonymous_audio.py",
            "scripts/festival_grade.py",
            "scripts/mahler_check.py",
            "scripts/fetch.py",
            "scripts/mahler_reference_proxy.py",
            "scripts/mahler_reference_grade.py",
        }
    )


def config(track, device, workers):
    return {
        "track": track,
        "readings": list(ARMS),
        "primary": PRIMARY,
        "installed": runtime(Path.cwd(), device),
        "mounted": mounted(),
        "chorus": chorus(track)[0],
        "device": device,
        "workers": workers,
        "seed": 401,
        "cache": "new empty",
        "input": "anonymous waveform",
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }


def plan(folder, track, device, workers):
    parts = inputs(track)
    source = [
        p for p in parts if Path(p).suffix in (".py", ".md", ".sha256") or p == str(CATALOGUE)
    ]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *source], stdout=subprocess.DEVNULL, check=True
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *source], check=True)
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    record = begin_run(
        Path.cwd(),
        folder,
        inputs=parts,
        outputs=[folder / name for name in ARTIFACTS],
        settings=config(track, device, workers),
    )
    return record.freeze_digest


def copy(source, target, seconds):
    info = sf.info(source)
    low, high = seconds
    if not low <= info.duration <= high:
        raise ValueError(f"Outside the declared duration range {seconds}")
    if info.frames * info.channels * 4 >= 2**32 - 1024:
        raise ValueError("Recording cannot fit the uncompressed interchange file")
    return copy_audio(source, target)


def acquire(folder, track, freeze):
    root = Path.cwd()
    spec = _freeze(root, folder.resolve(), freeze)
    if spec["settings"]["track"] != track or sorted(spec["inputs"]) != inputs(track):
        raise ValueError("Changed source list or acquisition track")
    if any((folder / f).exists() for f in (*ARTIFACTS, "seal.json")):
        raise FileExistsError("Keep the first acquired recording")
    entry = tracks()[track]
    url, errors = _download(entry["sources"], folder)
    source, wav, receipt = [folder / f for f in ARTIFACTS]
    with TemporaryDirectory(dir=folder) as tmp:
        target = Path(tmp) / "signal.wav"
        info = copy(source, target, entry["seconds"])
        os.link(target, wav)
    store(
        receipt,
        {
            "url": url,
            "errors": errors,
            "source": file_sha256(source),
            "wave": file_sha256(wav),
            "info": info,
            "decoder": sf.__libsndfile_version__,
        },
    )
    seal = FrozenRun(root, folder.resolve(), freeze).seal()
    verify_run(root, folder, seal)
    print("Audio", info, flush=True)
    return seal


def worker(wav, dest, cache, configuration, key):
    if configuration["mounted"] != mounted() or configuration["readings"] != list(ARMS):
        raise ValueError("Frozen worker changed before reading")
    dest.mkdir()
    cache.mkdir()
    execute(
        Path.cwd(),
        configuration["mounted"],
        read={str(AUDIO): wav},
        write={str(OUTPUT): dest, str(CACHE): cache},
        module="scripts.festival_listen",
        args=[key, configuration["device"], configuration["workers"]],
        cuda=configuration["device"] == "cuda",
    )


def read(folder, track, acquisition, out, partial=False):
    root = Path.cwd()
    items = verify_run(root, folder, acquisition)
    spec = json.loads((folder / "freeze.json").read_bytes())
    cfg = spec["settings"]
    if (
        cfg["track"] != track
        or sorted(spec["inputs"]) != inputs(track)
        or cfg["chorus"] != chorus(track)[0]
    ):
        raise ValueError("Inputs do not match the pre-acquisition plan")
    wav = folder / "performance.wav"
    key = items[str(wav)]
    dest = out / "predictions"
    cache = out / "evidence"
    choir = out / "chorus"
    with _guard(folder):
        started = out / "started.json"
        if partial:
            tag = json.loads(started.read_bytes())
            if tag["acquisition"] != acquisition or (out / "seal.json").exists():
                raise ValueError("Only a previously started, unsealed attempt may be closed")
            prediction = FrozenRun(root, out.resolve(), tag["forecast"])
            missing(out, cfg, key, "Interrupted before completion")
            cache.mkdir(exist_ok=True)
            if not any(cache.iterdir()):
                store(cache / "interrupted.json", tag)
            if cfg["chorus"]:
                choir.mkdir(exist_ok=True)
                if not (choir / "attempt.json").exists():
                    store(
                        choir / "attempt.json",
                        {"failure": "Interrupted before completion", "audio": key},
                    )
        else:
            if runtime(root, cfg["device"]) != cfg["installed"]:
                raise ValueError("Installed runtime changed before reading")
            prediction = begin_run(
                root,
                out,
                inputs=[*inputs(track), *items, folder / "seal.json", folder / "freeze.json"],
                outputs=[
                    started,
                    *(dest / m / "attempt.json" for m in ARMS),
                    *([choir / "attempt.json"] if cfg["chorus"] else []),
                ],
                output_dirs=[dest, cache, *([choir] if cfg["chorus"] else [])],
                settings=cfg | {"audio": key, "acquisition": acquisition},
            )
            store(started, {"acquisition": acquisition, "forecast": prediction.freeze_digest})
            print("Forecast freeze", prediction.freeze_digest, flush=True)
            try:
                worker(wav, dest, cache, cfg, key)
                if cfg["chorus"]:
                    from . import festival_choir

                    festival_choir.execute_once(
                        wav, cache, choir, cfg["chorus"], cfg["device"], key
                    )
                if runtime(root, cfg["device"]) != cfg["installed"]:
                    raise ValueError("Runtime changed during inference")
            except BaseException as exc:
                missing(out, cfg, key, repr(exc))
                if cfg["chorus"] and not (choir / "attempt.json").exists():
                    choir.mkdir(exist_ok=True)
                    store(choir / "attempt.json", {"failure": repr(exc), "audio": key})
                raise
        digest = prediction.seal()
        verify_run(root, out, digest)
        return digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("smoke", "plan", "acquire", "read", "seal-partial"))
    p.add_argument("track", type=int, choices=(1, 3, 5))
    p.add_argument("--digest")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=6)
    p.add_argument("--example", type=Path)
    p.add_argument("--name", default="first")
    a = p.parse_args()
    if not a.name.isalnum():
        p.error("Supply a simple trial label")
    folder = Path("runs/festival") / a.name / str(a.track)
    out = Path("outputs/festival") / a.name / str(a.track)
    if a.step == "smoke":
        if not a.example or a.name == "first":
            p.error("Use a separate test name and synthetic example")
        out.mkdir(parents=True)
        worker(
            a.example,
            out / "predictions",
            out / "evidence",
            config(a.track, a.device, a.workers),
            file_sha256(a.example),
        )
    elif a.step == "plan":
        print("Pre-acquisition freeze", plan(folder, a.track, a.device, a.workers))
    elif not a.digest:
        p.error("Use the preceding independent seal")
    elif a.step == "acquire":
        print("Acquisition seal", acquire(folder, a.track, a.digest))
    else:
        print("Forecast seal", read(folder, a.track, a.digest, out, a.step == "seal-partial"))


if __name__ == "__main__":
    main()
