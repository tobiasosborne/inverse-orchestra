"""Content-addressed NPZ caches for audio-derived arrays."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import FilePath, _atomic_file, _root_path, file_manifest, file_sha256, manifest_digest

_IDENTITY = "_provenance_sha256"


@dataclass(frozen=True)
class CacheKey:
    audio_sha256: str
    bundle_sha256: str

    @property
    def sha256(self) -> str:
        return manifest_digest({"audio": self.audio_sha256, "bundle": self.bundle_sha256})


class AudioCache:
    """Hash the producer bundle once, then hash audio once per cache lookup."""

    def __init__(
        self,
        root: Path,
        cache_dir: FilePath,
        *,
        source: Iterable[FilePath],
        weights: Iterable[FilePath],
        schema: str,
        settings: Mapping[str, object] | None = None,
    ) -> None:
        if not schema:
            raise ValueError("Declare the acoustic cache schema")
        self.root = root.resolve(strict=True)
        self.directory = _root_path(self.root, cache_dir)
        source_manifest = file_manifest(self.root, source)
        if not source_manifest:
            raise ValueError("Declare the acoustic producer source files")
        self.bundle_sha256 = manifest_digest(
            {
                "format": 1,
                "schema": schema,
                "source": source_manifest,
                "weights": file_manifest(self.root, weights),
                "settings": dict(settings or {}),
            }
        )

    def key(self, audio: FilePath) -> CacheKey:
        path = _root_path(self.root, audio)
        return CacheKey(file_sha256(path), self.bundle_sha256)

    def path(self, key: CacheKey) -> Path:
        if key.bundle_sha256 != self.bundle_sha256:
            raise ValueError("Cache key belongs to a different producer bundle")
        return _root_path(self.root, self.directory / f"{key.sha256}.npz")

    def load(self, key: CacheKey) -> dict[str, NDArray] | None:
        path = self.path(key)
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            return None
        with stream, np.load(stream, allow_pickle=False) as archive:
            if _IDENTITY not in archive or not np.array_equal(archive[_IDENTITY], key.sha256):
                raise ValueError(f"Cache provenance does not match: {path}")
            return {name: archive[name] for name in archive.files if name != _IDENTITY}

    def store(self, key: CacheKey, arrays: Mapping[str, ArrayLike]) -> Path:
        """Publish arrays under their expected provenance and refuse an overwrite."""
        path = self.path(key)
        if _IDENTITY in arrays:
            raise ValueError(f"Reserved cache array name: {_IDENTITY}")
        data = {name: np.asarray(value) for name, value in arrays.items()}
        if any(value.dtype.hasobject for value in data.values()):
            raise ValueError("Object arrays cannot be stored in an acoustic cache")
        with _atomic_file(path) as output:
            np.savez_compressed(output, **data, **{_IDENTITY: np.array(key.sha256)})
        return path
