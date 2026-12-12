"""Content-addressed NPZ caches for audio-derived arrays."""

from __future__ import annotations

import hashlib
import platform
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import FilePath, _atomic_file, _root_path, file_manifest, file_sha256, manifest_digest

_IDENTITY = "_provenance_sha256"
_CONTENT = "_content_sha256"


def _content(key, arrays):
    # Bind shape, type, member name and contents. A separate, externally
    # retained prediction seal is still needed for an accuracy claim.
    digests = {
        name: [
            list(a.shape),
            a.dtype.str,
            hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
        ]
        for name, a in arrays.items()
    }
    return manifest_digest({"cache_key": key.sha256, "arrays": digests})


def _stamp(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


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
        source, weights = tuple(source), tuple(weights)
        self._files = {
            _root_path(self.root, p): _stamp(_root_path(self.root, p)) for p in (*source, *weights)
        }
        source_manifest = file_manifest(self.root, source)
        if not source_manifest:
            raise ValueError("Declare the acoustic producer source files")
        self.bundle_sha256 = manifest_digest(
            {
                "format": 2,
                "numpy": np.__version__,
                "python": platform.python_version(),
                "schema": schema,
                "source": source_manifest,
                "weights": file_manifest(self.root, weights),
                "settings": dict(settings or {}),
            }
        )

        self._check_producer()

    def _check_producer(self):
        if any(_stamp(p) != before for p, before in self._files.items()):
            raise ValueError("Producer changed after cache initialization")

    def key(self, audio: FilePath) -> CacheKey:
        self._check_producer()
        path = _root_path(self.root, audio)
        return CacheKey(file_sha256(path), self.bundle_sha256)

    def path(self, key: CacheKey) -> Path:
        self._check_producer()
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
            arrays = {
                name: archive[name] for name in archive.files if name not in (_IDENTITY, _CONTENT)
            }
            if _CONTENT not in archive or not np.array_equal(
                archive[_CONTENT], _content(key, arrays)
            ):
                raise ValueError(f"Cache contents changed: {path}")
            return arrays

    def store(self, key: CacheKey, arrays: Mapping[str, ArrayLike]) -> Path:
        """Publish arrays under their expected provenance and refuse an overwrite."""
        path = self.path(key)
        if _IDENTITY in arrays or _CONTENT in arrays:
            raise ValueError(f"Reserved cache array name: {_IDENTITY}")
        data = {name: np.asarray(value) for name, value in arrays.items()}
        if any(value.dtype.hasobject for value in data.values()):
            raise ValueError("Object arrays cannot be stored in an acoustic cache")
        with _atomic_file(path) as output:
            np.savez_compressed(
                output,
                **data,
                **{_IDENTITY: np.array(key.sha256), _CONTENT: np.array(_content(key, data))},
            )
            self._check_producer()
        return path
