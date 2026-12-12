from pathlib import Path

import numpy as np
import pytest

from experiments.provenance import _write_record, file_sha256
from experiments.provenance.sections import (
    ARRAY_SHAPES,
    RECIPE,
    load_verified_sections,
    section_array_hashes,
)


def fit_record(tmp_path, *, status="verified", mismatched_arrays=False):
    weights = {name: np.ones(shape, np.float32) for name, shape in ARRAY_SHAPES.items()}
    files = {}
    for name in ("refit", "deployed"):
        if name == "deployed" and mismatched_arrays:
            weights["mean"][0] = 2
        path = tmp_path / f"{name}.npz"
        np.savez_compressed(path, **weights)
        files[name] = {
            "path": path.name,
            "sha256": file_sha256(path),
            "arrays": section_array_hashes(weights),
        }
    record = tmp_path / "training.json"
    digest = _write_record(
        record,
        {
            "format": 1,
            "recipe": RECIPE,
            "status": status,
            "annotations": {"missing/training.csv": "0" * 64},
            "evidence": {"missing/training.npz": "0" * 64},
            **files,
        },
    )
    return record, digest


def test_verified_sections_only_reads_record_and_model_artifacts(tmp_path, monkeypatch):
    record, digest = fit_record(tmp_path)
    reads = []
    read = Path.open

    def observe(path, *args, **kwargs):
        reads.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    weights = load_verified_sections(tmp_path, record, digest)
    assert set(weights) == set(ARRAY_SHAPES)
    assert reads == [record, tmp_path / "refit.npz", tmp_path / "deployed.npz"]


def test_verified_sections_refuses_unverified_or_differing_fit(tmp_path):
    record, digest = fit_record(tmp_path, status="different")
    with pytest.raises(ValueError, match="no matching verified fit"):
        load_verified_sections(tmp_path, record, digest)


def test_verified_sections_checks_both_file_and_array_digests(tmp_path):
    record, digest = fit_record(tmp_path, mismatched_arrays=True)
    with pytest.raises(ValueError, match="arrays differ"):
        load_verified_sections(tmp_path, record, digest)
    with (tmp_path / "refit.npz").open("ab") as stream:
        stream.write(b"altered")
    with pytest.raises(ValueError, match="artifact digest"):
        load_verified_sections(tmp_path, record, digest)
    with record.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="Record digest"):
        load_verified_sections(tmp_path, record, digest)
