"""A waveform-only return trip through both listeners in four fresh sandboxes."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.provenance import _write_record, begin_run, file_sha256, verify_run

from .anonymous_audio import execute
from .cycle_listen import ARMS, DEST, STUDENT, WAV
from .movement_read import CACHE, sources
from .movement_runtime import runtime
from .selfplay_forecast import DIGEST, MODEL, worker_files

BASE = Path("outputs/play-midi/the-tern")
FIRST = Path("outputs/tern/first")
WAVES = {
    "amsterdam": "979f7d1de367ae9af0bfc09dbe4a21338e10ec5fd2f653047f07a44c4f45d552",
    "dupage": "30dfe72b2912f8f6cc94d25d9eda53305de3ca75c10831bdf95da2b34aa1273f",
    "neutral": "394da8417b29c5949ebc8797724b3dc3bb151af0c2a3b2845a7fba1ab68efd6c",
    "procedural": "6f64b8cdfce418d29cc750e5f8e70abaf39d1260882dc5b42cd334008254e4c7",
}


def mounted():
    allowed = set(sources()) | set(map(str, worker_files())) | {"scripts/cycle_listen.py"}
    allowed.discard("scripts/selfplay_worker.py")
    if any(
        v.startswith(("data/", "outputs/", "benchmarks/", "symphony/midi_performance/"))
        or Path(v).suffix.lower() in (".mid", ".csv", ".musicxml", ".wav", ".pdf")
        for v in allowed - {"outputs/conductor/study/learned.npz"}
    ):
        raise ValueError("Unexpected reader input")
    return sorted(allowed)


def close_failed(folder, error):
    for method in ARMS:
        record = folder / method / "attempt.json"
        if not record.exists():
            _write_record(record, {"ok": False, "error": error})


def run(out, device):
    root = Path.cwd()
    files = mounted()
    model = MODEL / "listener.npz"
    waves = {key: BASE / name / "ensemble.wav" for name, key in WAVES.items()}
    if file_sha256(model) != DIGEST or not all(file_sha256(p) == k for k, p in waves.items()):
        raise ValueError("Changed teaching model or released waveform")
    secured = [
        *files,
        Path(__file__),
        "scripts/anonymous_audio.py",
        "scripts/selfplay_forecast.py",
        "benchmarks/tern.md",
    ]
    sources_only = [str(v) for v in secured if Path(v).suffix in (".py", ".md", ".sha256")]
    subprocess.run(
        ["git", "ls-files", "--error-unmatch", *sources_only], check=True, stdout=subprocess.DEVNULL
    )
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *sources_only], check=True)
    profile = runtime(root, device)
    trial = begin_run(
        root,
        out,
        inputs=[*secured, *waves.values(), model],
        output_dirs=[out / k for k in waves],
        settings={
            "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "worker": files,
            "device": device,
            "seed": 401,
            "installed": profile,
            "thresholds": "fixed",
            "model": DIGEST,
            "arms": ARMS,
            "audio": sorted(waves),
            "primary": "pooled",
            "against": "single",
            "criterion": "section, pitch, ordinal measure, meter and rational offset",
        },
    )
    print("Freeze", trial.freeze_digest, flush=True)
    for k in sorted(waves):
        folder = out / k
        folder.mkdir()
        print("Recording", k, flush=True)
        try:
            with TemporaryDirectory(dir="runs") as temp:
                execute(
                    root,
                    files,
                    read={WAV: waves[k], STUDENT: model},
                    write={CACHE: Path(temp), DEST: folder},
                    module="scripts.cycle_listen",
                    args=(device,),
                    cuda=device == "cuda",
                )
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            close_failed(
                folder, f"Worker failure: {type(exc).__name__} {getattr(exc, 'returncode', '')}"
            )
            print(type(exc).__name__, getattr(exc, "returncode", ""), flush=True)
        close_failed(folder, "Worker exited without a complete result")
    if profile != runtime(root, device):
        raise ValueError("Runtime changed under the trial")
    digest = trial.seal()
    verify_run(root, out, digest)
    print("Forecast seal", digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=FIRST)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    run(a.out, a.device)
