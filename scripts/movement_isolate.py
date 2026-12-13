"""Run an anonymous Linux movement trial with only the declared sources and weights."""

import argparse
import subprocess
from pathlib import Path

from experiments.provenance import file_sha256

from .classical_gate import record_write, verify_freeze
from .movement_read import CACHE, LOCK, OUTPUT, WAVE
from .movement_runtime import runtime


def invocation(root, inputs, lock, audio, cache, output, freeze_digest, wave_digest):
    """Expose neither the original recording metadata nor the rest of the checkout."""
    # Mount the virtual environment and OS runtime. The two writable research
    # folders must be new or empty, and live outside each other.
    command = [
        "bwrap",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--cap-drop",
        "ALL",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/etc/ld.so.cache",
        "/etc/ld.so.cache",
        "--ro-bind",
        "/sys/devices/system/cpu",
        "/sys/devices/system/cpu",
        "--symlink",
        "usr/bin",
        "/bin",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--dev",
        "/dev",
        "--tmpfs",
        "/dev/shm",
        "--proc",
        "/proc",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        str(root / ".venv"),
        "/venv",
        "--dir",
        "/work",
    ]
    for node in [Path("/dev/dxg"), *sorted(Path("/dev").glob("nvidia*"))]:
        if node.is_char_device():
            command += ["--dev-bind", str(node), str(node)]
    for key, value in {
        "PATH": "/venv/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "LC_ALL": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/pycache",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }.items():
        command += ["--setenv", key, value]
    for name in sorted(inputs):
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or p.is_relative_to("runs/classical/private"):
            raise ValueError("Unsafe exposure in the inference manifest")
        command += ["--ro-bind", str(root / p), str(Path("/work") / p)]
    for src, dst in ((lock, LOCK), (audio, WAVE)):
        command += ["--ro-bind", str(src), str(Path("/work") / dst)]
    for src, dst in ((cache, CACHE), (output, OUTPUT)):
        command += ["--bind", str(src), str(Path("/work") / dst)]
    return command + [
        "--chdir",
        "/work",
        "/venv/bin/python",
        "-u",
        "-m",
        "scripts.movement_read",
        "infer",
        freeze_digest,
        wave_digest,
    ]


def close_failures(root, variants, audio_digest, reason):
    """Preserve partial output. Never replace a completed arm."""
    for name, directory in variants.items():
        dest = root / directory
        dest.mkdir(exist_ok=True, parents=True)
        record = dest / "attempt.json"
        if not record.exists():
            record_write(record, {"audio": audio_digest, "method": name, "failure": reason})


def run(root, freeze_digest, wave_digest):
    root = root.resolve(strict=True)
    lock, audio = root / LOCK, root / WAVE
    cache, output = root / "runs/classical/observations", root / OUTPUT
    frozen = verify_freeze(root, str(LOCK), freeze_digest)
    if file_sha256(audio) != wave_digest:
        raise ValueError("Wrong recording")
    if any((root / p).exists() for p in frozen["variants"].values()):
        raise FileExistsError("Keep the original attempts")
    first = root / "runs/classical/started.json"
    record_write(first, {"freeze": freeze_digest, "audio": wave_digest})
    try:
        for folder in (cache, output):
            if folder.resolve() != folder or (
                folder.exists() and (not folder.is_dir() or any(folder.iterdir()))
            ):
                raise FileExistsError("Supply empty cache and prediction directories")
            folder.mkdir(exist_ok=True, parents=True)
        cfg = frozen["settings"]
        if runtime(root, cfg["device"]) != cfg["runtime"]:
            raise ValueError("Installed runtime differs from the frozen environment")
        command = invocation(
            root, frozen["inputs"], lock, audio, cache, output, freeze_digest, wave_digest
        )
        subprocess.run(command, check=True)
        if runtime(root, cfg["device"]) != cfg["runtime"]:
            raise ValueError("Runtime changed during inference")
        verify_freeze(root, str(LOCK), freeze_digest)
        if file_sha256(audio) != wave_digest:
            raise ValueError("Source changed during the performance")
        if not all((root / p / "attempt.json").is_file() for p in frozen["variants"].values()):
            raise ValueError("Worker omitted an attempt")
    except BaseException as exc:
        # Even a failed import or unavailable device must leave a durable
        # first attempt. Only the exception class is public to the grade.
        if output.resolve() == output:
            close_failures(
                root, frozen["variants"], wave_digest, "Isolated worker: " + type(exc).__name__
            )
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze_digest")
    p.add_argument("wave_digest")
    args = p.parse_args()
    run(Path.cwd(), args.freeze_digest, args.wave_digest)
