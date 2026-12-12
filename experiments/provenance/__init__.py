"""Freeze experimental inputs and seal first predictions before releasing references."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

FilePath = str | Path
Manifest = dict[str, str]


def file_sha256(path: FilePath) -> str:
    """Stream an ordinary file and reject changes during the read."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    with path.open("rb") as source:
        before = os.fstat(source.fileno())
        digest = hashlib.file_digest(source, "sha256").hexdigest()
        after = path.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ):
            raise ValueError(f"File changed while hashing: {path}")
    return digest


def _root_path(root: Path, path: FilePath) -> Path:
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    if not path.is_relative_to(root) or ".." in path.parts or path.resolve() != path:
        raise ValueError(f"Expected a path inside the root without symlinks: {path}")
    return path


def file_manifest(root: Path, paths: Iterable[FilePath]) -> Manifest:
    """Hash nominated files, using sorted paths relative to root."""
    root = root.resolve(strict=True)
    names = sorted({_root_path(root, path) for path in paths})
    return {path.relative_to(root).as_posix(): file_sha256(path) for path in names}


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode()


def manifest_digest(manifest: Mapping[str, object]) -> str:
    return hashlib.sha256(_json_bytes(dict(manifest))).hexdigest()


@contextmanager
def _atomic_file(path: Path) -> Iterator[BinaryIO]:
    """Publish a complete file exclusively, using a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as temporary:
        yield temporary.file
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _write_record(path: Path, record: dict[str, object]) -> str:
    data = _json_bytes(record)
    with _atomic_file(path) as output:
        output.write(data)
    return hashlib.sha256(data).hexdigest()


def _read_record(path: Path, digest: str) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Record digest does not match: {path}")
    record = json.loads(data)
    if not isinstance(record, dict) or record.get("format") != 1:
        raise ValueError(f"Unrecognized record format: {path}")
    return record


def _verify_files(root: Path, expected: Manifest) -> None:
    for name in sorted(expected):
        path = _root_path(root, name)
        if file_sha256(path) != expected[name]:
            raise ValueError(f"File digest does not match: {name}")


def _outputs(root: Path, files: list[str], directories: list[str]) -> Manifest:
    paths = {_root_path(root, path) for path in files}
    for directory in directories:
        folder = _root_path(root, directory)
        if not folder.is_dir():
            raise ValueError(f"Missing prediction directory: {directory}")
        members = set()
        for path in folder.rglob("*"):
            _root_path(root, path)
            if not path.is_dir():
                members.add(path)
        if not members:
            raise ValueError(f"Empty prediction directory: {directory}")
        paths.update(members)
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty prediction: {path.relative_to(root)}")
    return file_manifest(root, paths)


def _freeze(root: Path, directory: Path, digest: str) -> dict:
    spec = _read_record(_root_path(root, directory / "freeze.json"), digest)
    if spec.get("run") != directory.relative_to(root).as_posix():
        raise ValueError("Freeze record belongs to a different run directory")
    _verify_files(root, spec["inputs"])
    return spec


@dataclass(frozen=True)
class FrozenRun:
    """Handle returned only after reserving a new run and freezing its input files."""

    root: Path
    directory: Path
    freeze_digest: str

    def seal(self) -> str:
        """Hash complete predictions once and return the seal digest to retain separately."""
        seal_path = _root_path(self.root, self.directory / "seal.json")
        if seal_path.exists():
            raise FileExistsError(seal_path)
        spec = _freeze(self.root, self.directory, self.freeze_digest)
        outputs = _outputs(self.root, spec["outputs"], spec["output_dirs"])
        return _write_record(
            seal_path,
            {"format": 1, "run": spec["run"], "freeze": self.freeze_digest, "outputs": outputs},
        )


def begin_run(
    root: Path,
    run_dir: FilePath,
    *,
    inputs: Iterable[FilePath],
    outputs: Iterable[FilePath] = (),
    output_dirs: Iterable[FilePath] = (),
    settings: Mapping[str, object] | None = None,
) -> FrozenRun:
    """Reserve a new run and declare its outputs before starting inference.

    Give every required prediction as an explicit output to catch a partial run
    even when its output directory contains other completed predictions.
    Paths are relative to root, including the output declarations.
    """
    root = root.resolve(strict=True)
    directory = _root_path(root, run_dir)
    if directory == root:
        raise ValueError("The run directory must be below the root")
    if directory.exists():
        raise FileExistsError(directory)

    recorded_inputs = file_manifest(root, inputs)
    if not recorded_inputs:
        raise ValueError("Declare the experiment inputs")
    files = sorted({_root_path(root, path) for path in outputs})
    folders = sorted({_root_path(root, path) for path in output_dirs})
    if not files and not folders:
        raise ValueError("Declare at least one prediction")
    reserved = {directory, directory / "freeze.json", directory / "seal.json"}
    for path in files + folders:
        if not path.is_relative_to(directory) or path in reserved:
            raise ValueError(f"Prediction path must be inside the run directory: {path}")
    spec = {
        "format": 1,
        "run": directory.relative_to(root).as_posix(),
        "inputs": recorded_inputs,
        "outputs": [path.relative_to(root).as_posix() for path in files],
        "output_dirs": [path.relative_to(root).as_posix() for path in folders],
        "settings": dict(settings or {}),
    }
    # Reject invalid settings before reserving a directory that cannot be reused.
    _json_bytes(spec)
    directory.mkdir(parents=True)
    return FrozenRun(root, directory, _write_record(directory / "freeze.json", spec))


def verify_run(root: Path, run_dir: FilePath, seal_digest: str) -> Manifest:
    """Check original inputs and predictions against the independently retained seal digest."""
    root = root.resolve(strict=True)
    directory = _root_path(root, run_dir)
    seal_file = _root_path(root, directory / "seal.json")
    if not seal_file.is_file():
        raise ValueError(f"No prediction seal: {directory}")
    seal = _read_record(seal_file, seal_digest)
    if seal.get("run") != directory.relative_to(root).as_posix():
        raise ValueError("Prediction seal belongs to a different run directory")
    spec = _freeze(root, directory, seal["freeze"])
    outputs = _outputs(root, spec["outputs"], spec["output_dirs"])
    if outputs != seal["outputs"]:
        raise ValueError("Predictions differ from the sealed files")
    return outputs
