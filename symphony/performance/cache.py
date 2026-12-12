"""Content-addressed disk block cache with strict size budget and atomic parallel-safe I/O."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import threading
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np

from .config import PERFORMANCE_VERSION, PerformanceConfig, PlayerSpec, canonical_json
from .planner import ScheduledEvent
from .synth import EventVoice

_HEADER_FMT = "<4sIII"  # magic b'IOB3', total_samples, nz_start, nz_end
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_MAGIC = b"IOB3"
_TAG_SIZE = 16


def block_cache_key(
    player: PlayerSpec,
    events: tuple[ScheduledEvent, ...],
    block_start_idx: int,
    block_end_idx: int,
    backend_id: str,
    config: PerformanceConfig,
) -> str:
    """Compute a deterministic SHA-256 key covering ONLY the dry inputs to this player block.

    Excludes stage coordinates, room settings, limiter, and unrelated blocks/chairs so room
    changes and localized edits achieve maximum dry cache reuse.
    """
    sr = config.sample_rate
    t0 = block_start_idx / sr
    t1 = block_end_idx / sr
    local_events = [
        ev.to_cache_tuple()
        for ev in events
        if not (ev.support_end_s < t0 or ev.support_start_s > t1)
    ]
    payload: dict[str, Any] = {
        "version": PERFORMANCE_VERSION,
        "sample_rate": sr,
        "a4_hz": config.a4_hz,
        "seed": config.seed,
        "backend": backend_id,
        "allow_fallback": config.allow_fallback,
        "player": player.dry_dict(),
        "toggles": config.toggles.dry_dict(),
        "block": [block_start_idx, block_end_idx],
        "events": local_events,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class BlockCache:
    """Thread-safe, disk-bounded content-addressed cache for dry float32 player blocks."""

    def __init__(self, root: str | Path, *, max_bytes: int = 1_500_000_000) -> None:
        self.root = Path(root)
        self.max_bytes = int(max_bytes)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._estimated_bytes: int | None = None

    def _entry_path(self, key: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{64}", key):
            raise ValueError("Invalid cache digest")
        bucket = self.root / key[:2]
        path = bucket / f"{key}.f32"
        if bucket.is_symlink() or path.is_symlink():
            raise ValueError("Untrusted cache link")
        return path

    def _members(self):
        for sub in self.root.iterdir():
            if not re.fullmatch(r"[a-f0-9]{2}", sub.name) or sub.is_symlink() or not sub.is_dir():
                continue
            for item in sub.glob("*.f32"):
                if not item.name.startswith(sub.name) or not re.fullmatch(
                    r"[a-f0-9]{64}", item.stem
                ):
                    continue
                try:
                    if item.is_symlink() or not item.is_file():
                        continue
                    with item.open("rb") as f:
                        if f.read(4) != _MAGIC:
                            continue
                    yield item, item.stat()
                except OSError:
                    continue

    def clear(self):
        """Remove only files from this cache format, preserving unrelated audio."""
        with self._lock:
            for path, _ in self._members():
                path.unlink(missing_ok=True)
            self._estimated_bytes = None

    def get(self, key: str, expected_samples: int) -> np.ndarray | None:
        hit = self.read_block(key, expected_samples)
        return None if hit is None else hit[0]

    def read_block(
        self, key: str, expected_samples: int
    ) -> tuple[np.ndarray, dict[str, EventVoice]] | None:
        """Recover exactly the same provenance as a fresh call to render_player_block."""
        path = self._entry_path(key)
        if not path.is_file():
            return None
        try:
            raw = path.read_bytes()
            if len(raw) < _HEADER_SIZE + _TAG_SIZE:
                return None
            raw, tag = raw[:-_TAG_SIZE], raw[-_TAG_SIZE:]
            if tag != hashlib.blake2b(raw, key=bytes.fromhex(key), digest_size=_TAG_SIZE).digest():
                return None
            magic, total_n, nz_lo, nz_hi = struct.unpack_from(_HEADER_FMT, raw, 0)
            if magic != _MAGIC or total_n != expected_samples or nz_lo > nz_hi or nz_hi > total_n:
                return None
            expected_payload = (nz_hi - nz_lo) * 4
            if len(raw) - _HEADER_SIZE < expected_payload:
                return None
            out = np.zeros(total_n, dtype=np.float32)
            if nz_hi > nz_lo:
                out[nz_lo:nz_hi] = np.frombuffer(
                    raw, dtype=np.float32, count=nz_hi - nz_lo, offset=_HEADER_SIZE
                )
            extra = raw[_HEADER_SIZE + expected_payload :]
            records = json.loads(extra) if extra else {}
            if not isinstance(records, dict):
                return None
            voices = {k: EventVoice(**v) for k, v in records.items()}
            # Touch mtime lazily for LRU tracking.
            os.utime(path, None)
            return out, voices
        except (OSError, ValueError, TypeError):
            return None

    def put(self, key: str, block: np.ndarray, voices: dict[str, EventVoice] | None = None) -> None:
        arr = np.ascontiguousarray(block, dtype=np.float32)
        nz = np.flatnonzero(arr)
        if len(nz) == 0:
            nz_lo, nz_hi = 0, 0
            payload = b""
        else:
            nz_lo = int(nz[0])
            nz_hi = int(nz[-1]) + 1
            payload = arr[nz_lo:nz_hi].tobytes()
        if voices:
            payload += canonical_json({k: asdict(v) for k, v in voices.items()}).encode()
        header = struct.pack(_HEADER_FMT, _MAGIC, len(arr), nz_lo, nz_hi)
        path = self._entry_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tag = hashlib.blake2b(
            header + payload, key=bytes.fromhex(key), digest_size=_TAG_SIZE
        ).digest()
        written = len(header) + len(payload) + len(tag)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            try:
                f.write(header)
                f.write(payload)
                f.write(tag)
                f.flush()
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        with self._lock:
            if self._estimated_bytes is None:
                self._estimated_bytes = self._scan_bytes_unlocked()
            else:
                self._estimated_bytes += written
            if self._estimated_bytes > self.max_bytes:
                self._enforce_budget_unlocked()

    def _scan_bytes_unlocked(self) -> int:
        return sum(st.st_size for item, st in self._members())

    def total_bytes(self) -> int:
        with self._lock:
            return self._scan_bytes_unlocked()

    def _enforce_budget_unlocked(self) -> None:
        entries: list[tuple[float, int, Path]] = []
        total = 0
        for item, st in self._members():
            entries.append((st.st_mtime, st.st_size, item))
            total += st.st_size
        self._estimated_bytes = total
        if total <= self.max_bytes:
            return
        # Evict least-recently-used blocks until comfortably under 90% of budget.
        entries.sort(key=lambda e: e[0])
        target = int(self.max_bytes * 0.90)
        for _mtime, size, path in entries:
            if total <= target:
                break
            try:
                path.unlink()
                total -= size
            except OSError:
                pass
        self._estimated_bytes = total
