"""Load section parameters from an independently checked BSED fit record."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import FilePath, _read_record, _root_path

RECIPE = "orchestra.train:bsed-01-10-takes-1-4"
ARRAY_SHAPES = {
    "mean": (317,),
    "scale": (317,),
    "w1": (6, 317, 96),
    "b1": (6, 96),
    "w2": (6, 96, 13),
    "b2": (6, 13),
}


def section_array_hashes(arrays: Mapping[str, NDArray]) -> dict[str, str]:
    """Validate the section classifier format and hash its six arrays."""
    if arrays.keys() != ARRAY_SHAPES.keys():
        raise ValueError("Unexpected section model arrays")
    hashes = {}
    for key, shape in ARRAY_SHAPES.items():
        array = arrays[key]
        if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid section model array: {key}")
        hashes[key] = hashlib.sha256(array.astype("<f4", copy=False).tobytes()).hexdigest()
    if np.any(arrays["scale"] <= 0):
        raise ValueError("Invalid section feature scales")
    return hashes


def _load_artifact(path: Path, expected_digest: str) -> dict[str, NDArray]:
    # Hash and load the same bytes so the checked file cannot be swapped between operations.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError(f"Section model artifact digest does not match: {path}")
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        return dict(archive)


def load_verified_sections(
    root: Path,
    record_path: FilePath,
    record_digest: str,
    *,
    artifact: FilePath | None = None,
) -> dict[str, NDArray]:
    """Load verified weights using only the pinned fit record and the two model files."""
    root = root.resolve(strict=True)
    record = _read_record(_root_path(root, record_path), record_digest)
    if record.get("recipe") != RECIPE or record.get("status") != "verified":
        raise ValueError("Section model has no matching verified fit")
    refit = record["refit"]
    deployed = record["deployed"]
    fit_arrays = _load_artifact(_root_path(root, refit["path"]), refit["sha256"])
    weights = _load_artifact(
        _root_path(root, artifact if artifact is not None else deployed["path"]),
        deployed["sha256"],
    )
    fit_hashes = section_array_hashes(fit_arrays)
    deployed_hashes = section_array_hashes(weights)
    if fit_hashes != deployed_hashes or fit_hashes != refit["arrays"]:
        raise ValueError("Section model arrays differ from the verified fit")
    if deployed_hashes != deployed["arrays"]:
        raise ValueError("Section model arrays differ from the recorded deployment")
    return weights
