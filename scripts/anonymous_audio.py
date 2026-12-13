"""Small Linux worker for predeclared, waveform-only experiments.

Each job mounts its own code and model allowlist and explicit data bindings.
The worker has a fresh home and temporary storage. Neither the host checkout
nor network services are available to it.
"""

import os
import subprocess
from pathlib import Path


def _destination(name):
    key = Path(name)
    if key.is_absolute() or not key.parts or ".." in key.parts:
        raise ValueError(f"Expected a relative worker path: {name}")
    return Path("/work") / key


def invocation(root, sources, *, read, write, module, args=(), cuda=False):
    """Build argv with one mount per source, model and data path."""
    root = Path(root).resolve(strict=True)
    env = {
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
        "DETTATO_WEIGHTS": "/work/weights",
    }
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
    for node in [Path("/dev/dxg"), *sorted(Path("/dev").glob("nvidia*"))] if cuda else ():
        if node.is_char_device():
            command.extend(("--dev-bind", str(node), str(node)))
    for key, value in env.items():
        command.extend(("--setenv", key, value))
    bound = {}

    def mount(host, name, writable=False, source=False):
        target = _destination(name)
        path = (root / host).absolute()
        if path.resolve(strict=True) != path or path == root or not path.is_relative_to(root):
            raise ValueError("A binding escapes the local tree or uses a symbolic link")
        if source and not path.is_file():
            raise ValueError("Expose individual code or weight files, never a package directory")
        if writable and (not path.is_dir() or any(path.iterdir())):
            raise ValueError("Choose an empty directory for every output")
        for dst, (other, rw) in bound.items():
            if target.is_relative_to(dst) or dst.is_relative_to(target):
                raise ValueError("Overlapping names in the worker")
            if (rw or writable) and (path.is_relative_to(other) or other.is_relative_to(path)):
                raise ValueError("An output aliases another binding")
        bound[target] = path, writable
        command.extend(("--bind" if writable else "--ro-bind", str(path), str(target)))

    for name in sorted(map(str, sources)):
        mount(name, name, source=True)
    for name, path in read.items():
        mount(path, name)
    for name, path in write.items():
        mount(path, name, writable=True)
    return command + ["--chdir", "/work", "/venv/bin/python", "-u", "-m", module, *map(str, args)]


def execute(root, sources, **kwargs):
    if os.name != "posix":
        raise RuntimeError("The isolated reader requires Linux and Bubblewrap")
    subprocess.run(invocation(root, sources, **kwargs), check=True)
