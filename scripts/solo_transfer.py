"""First recording transfer of the single-voice reader on a previously studied work."""

import argparse
import json
import subprocess
from pathlib import Path

import soundfile as sf

from experiments.aria.solo import METHODS
from experiments.provenance import (
    FrozenRun,
    _freeze,
    _root_path,
    begin_run,
    file_sha256,
    verify_run,
)

from .anonymous_audio import execute
from .concert_transfer import _download, _guard, copy_audio, store
from .movement_runtime import runtime
from .solo_read import CACHE, DEST, WAV, sources

PLAN = Path("benchmarks/urlicht-transfer.json")
PROTOCOL = Path("benchmarks/urlicht-transfer.md")
HOME = Path("runs/aria/concert")
OUT = Path("outputs/aria/concert")


def plan(device):
    files = sources()
    host = [
        PLAN,
        PROTOCOL,
        Path(__file__),
        "scripts/anonymous_audio.py",
        "scripts/solo_check.py",
        "scripts/singing_proxy.py",
        "scripts/mahler_check.py",
        "scripts/mahler_reference_proxy.py",
        "scripts/concert_transfer.py",
        "scripts/movement_runtime.py",
    ]
    relevant = [str(f) for f in (*host, *files) if str(f).endswith(".py") or f in (PLAN, PROTOCOL)]
    relevant = [str(Path(f).resolve().relative_to(Path.cwd())) for f in relevant]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *relevant], check=True, stdout=subprocess.DEVNULL
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *relevant], check=True)
    subprocess.run(["sha256sum", "-c", "--quiet", "scripts/models.sha256"], check=True)
    run = begin_run(
        Path.cwd(),
        HOME,
        inputs=[*files, *host],
        settings={
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "device": device,
            "runtime": runtime(Path.cwd(), device),
            "primary": "solo",
            "methods": list(METHODS),
            "files": files,
            "seed": 401,
            "information": "one anonymous waveform, one dominant singer",
        },
        outputs=[HOME / f for f in ("source.bin", "performance.wav", "receipt.json")],
    )
    print("Pre-acquisition freeze", run.freeze_digest)


def acquire(digest):
    folder = HOME.resolve()
    frozen = _freeze(Path.cwd(), folder, digest)
    if frozen["settings"]["files"] != sources():
        raise ValueError("Changed inputs")
    if (folder / "source.bin").exists():
        raise FileExistsError("The first download must be preserved")
    info = json.loads(PLAN.read_bytes())
    url, errors = _download(info["sources"], folder)
    source, wav = folder / "source.bin", folder / "performance.wav"
    header = sf.info(source)
    lo, hi = info["duration_seconds"]
    if not lo <= header.duration <= hi:
        raise ValueError("Unexpected recording length")
    decoded = copy_audio(source, wav)
    store(
        folder / "receipt.json",
        {
            "url": url,
            "errors": errors,
            "source": file_sha256(source),
            "wave": file_sha256(wav),
            "decoded": decoded,
            "libsndfile": sf.__libsndfile_version__,
        },
    )
    signature = FrozenRun(Path.cwd(), folder, digest).seal()
    verify_run(Path.cwd(), folder, signature)
    print("Acquisition seal", signature)


def execute_once(wav, out, files, device, key):
    if files != sources() or file_sha256(wav) != key:
        raise ValueError("Listener manifest changed before forecast")
    prediction, cache = out / "reading", out / "evidence"
    prediction.mkdir()
    cache.mkdir()
    execute(
        Path.cwd(),
        files,
        read={str(WAV): wav},
        write={str(DEST): prediction, str(CACHE): cache},
        module="scripts.solo_read",
        args=[key, device],
        cuda=device == "cuda",
    )
    if file_sha256(wav) != key:
        raise ValueError("Recording changed during forecast")
    return json.loads((prediction / "attempt.json").read_bytes())


def forecast(seal, *, partial=False):
    root = Path.cwd()
    files = verify_run(root, HOME, seal)
    settings = json.loads((HOME / "freeze.json").read_bytes())["settings"]
    device = settings["device"]
    wav = HOME / "performance.wav"
    key = files[str(wav)]
    if not partial and (
        settings["runtime"] != runtime(root, device) or settings["files"] != sources()
    ):
        raise ValueError("Different execution environment")
    with _guard(HOME):
        attempt = OUT / "reading" / "attempt.json"
        if partial:
            tag = json.loads((OUT / "started.json").read_bytes())
            if (OUT / "seal.json").exists() or tag["source"] != seal:
                raise ValueError("Only interrupted first attempts can be closed")
            trial = FrozenRun(root, OUT.resolve(), tag["forecast"])
            if not attempt.exists():
                store(attempt, {"audio": key, "failure": "Interrupted"})
            store(OUT / "evidence" / "interrupted.json", tag)
        else:
            trial = begin_run(
                root,
                OUT,
                inputs=[
                    *settings["files"],
                    wav,
                    PLAN,
                    PROTOCOL,
                    Path(__file__),
                    HOME / "seal.json",
                    HOME / "freeze.json",
                    "scripts/anonymous_audio.py",
                    "scripts/movement_runtime.py",
                    "scripts/concert_transfer.py",
                ],
                outputs=[OUT / "started.json", attempt],
                output_dirs=[OUT / "reading", OUT / "evidence"],
                settings=settings | {"audio": key, "source": seal},
            )
            store(OUT / "started.json", {"forecast": trial.freeze_digest, "source": seal})
            try:
                result = execute_once(wav, OUT, settings["files"], device, key)
                if runtime(root, device) != settings["runtime"] or result.get("audio") != key:
                    raise ValueError("Unverifiable worker result")
            except BaseException as exc:
                if not attempt.exists():
                    store(attempt, {"audio": key, "failure": type(exc).__name__})
                raise
            store(OUT / "evidence" / "worker.json", {"mode": "complete", "audio": key})
        first = trial.seal()
        verify_run(root, OUT, first)
        print("Forecast seal", first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("smoke", "plan", "acquire", "read", "seal-partial"))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--digest")
    p.add_argument("--example", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.stage == "smoke":
        if not a.example or not a.out or _root_path(Path.cwd(), a.out) == OUT.resolve():
            p.error("Supply an original example and fresh output location")
        a.out.mkdir(parents=True)
        print(execute_once(a.example, a.out, sources(), a.device, file_sha256(a.example)))
    elif a.stage == "plan":
        plan(a.device)
    elif not a.digest:
        p.error("Supply the preceding --digest")
    elif a.stage == "acquire":
        acquire(a.digest)
    else:
        forecast(a.digest, partial=a.stage == "seal-partial")
