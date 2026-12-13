"""Asset-free checks for the isolated secondary worker and post-seal boundary."""

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.provenance import file_sha256
from experiments.sections.views import VIEWS
from experiments.singing import PITCH_MIN
from scripts import anonymous_audio, festival_choir
from scripts.choir_read_grade import sample_set


def test_allowlist_is_fixed_and_excludes_musical_references(monkeypatch, tmp_path):
    files = festival_choir.sources()
    assert len(set(files)) == len(files)
    # Check every allowed local asset by name. A clean checkout contains
    # only the source files, while the actual runner hashes each asset.
    assert {k for k in files if k.startswith("runs/")} == {
        "runs/choir-read/calibration/config.json",
        "runs/choir-read/ensemble/net.npz",
        "runs/choir-read/fit/net.npz",
        "runs/lied/bank/model.json",
        *(f"runs/lied/bank/{code}.npz" for code in "abc"),
    }
    assert all(Path(k).is_file() for k in files if not k.startswith("runs/"))
    assert all(Path(k).parts[0] in ("experiments", "scripts", "runs") for k in files)
    assert {k for k in files if k.startswith("scripts/")} == {"scripts/festival_choir.py"}
    assert not set(files).intersection(festival_choir.host_sources())
    monkeypatch.chdir(tmp_path)
    for name in ("experiments/choir_read/new.py", "scripts/event.py", "runs/lied/bank/late.npz"):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert files == festival_choir.sources()


def test_per_file_mounts_never_expose_the_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    wav = Path("wave.wav")
    wav.write_bytes(b"fixture")
    key = file_sha256(wav)
    path = Path("observations")
    path.mkdir()
    dest = Path("decision")
    for v in VIEWS:
        (path / (v.name + ".npz")).write_bytes(v.name.encode())
    (path / "answer").write_bytes(b"unavailable")

    class Store:
        def __init__(self, directory):
            assert directory == path

        def load(self, view, sha):
            assert sha == key

        def path(self, view, sha):
            assert sha == key
            return path / (view.name + ".npz")

    def isolated(root, files, *, read, write, module, args, cuda):
        assert root == Path.cwd() and files == festival_choir.sources()
        assert set(read.values()) == {wav, *(path / (v.name + ".npz") for v in VIEWS)}
        assert write == {"reading": dest} and module == "scripts.festival_choir"
        assert not cuda and args[:3] == ("worker", key, "cpu")
        evidence = dest / "evidence.npz"
        evidence.write_bytes(b"control")
        info = {
            "audio": key,
            "config": festival_choir.DIGEST,
            "evidence": file_sha256(evidence),
            "views": dict(zip(festival_choir.NAMES, args[3:], strict=True)),
        }
        (dest / "attempt.json").write_text(json.dumps(info))

    monkeypatch.setattr("experiments.sections.views.Views", Store)
    monkeypatch.setattr(anonymous_audio, "execute", isolated)
    args = (wav, path, dest, festival_choir.sources(), "cpu")
    with pytest.raises(ValueError):
        festival_choir.execute_once(*args, "a" * 64)
    assert festival_choir.execute_once(*args, key)["audio"] == key


def test_festival_sample_matches_the_first_proxy_grid():
    x = np.zeros((55, 251), bool)
    x[5:9, 10:63] = True
    a = festival_choir.sample_set(x, 50, 5)
    assert np.array_equal(a, sample_set(x, 50, 5))
    assert a[3, PITCH_MIN + 5] and not a[0].any()
    x[9, 15] = True
    with pytest.raises(ValueError):
        festival_choir.sample_set(x, 50, 5)


def test_no_proxy_grading_without_prediction_seal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="No prediction seal"):
        festival_choir.grade("missing", "x", "audio.wav", "attempt", "report")
    assert not Path("report").exists()
