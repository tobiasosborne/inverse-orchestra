"""Fingerprint the installed Python environment before and after the isolated run."""

import shutil
import subprocess
import sys
from pathlib import Path

from experiments.provenance import file_sha256, manifest_digest


def installed(path):
    """Every regular file in the venv except regenerable Python bytecode."""
    paths = sorted(
        p
        for p in path.rglob("*")
        if "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo") and p.is_file()
    )
    if not paths:
        raise ValueError("Empty Python runtime")
    return {p.relative_to(path).as_posix(): file_sha256(p.resolve()) for p in paths}


def runtime(root, device):
    files = installed(root / ".venv")
    driver, cuda, accelerator = None, None, "cpu"
    if device == "cuda":
        import torch

        accelerator = torch.cuda.get_device_name(0)
        cuda = torch.version.cuda
        command = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
        if Path(command).is_file():
            driver = (
                subprocess.check_output(
                    [command, "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                )
                .strip()
                .splitlines()[0]
            )
    return {
        "python_sha256": file_sha256(Path(sys.executable).resolve()),
        "environment_sha256": manifest_digest(files),
        "files": len(files),
        "accelerator": accelerator,
        "driver": driver,
        "cuda": cuda,
    }
