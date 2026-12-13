"""Contract checks for an isolated, one-attempt movement reading."""

import json
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.orchestral_evidence import Evidence
from experiments.provenance import file_sha256
from scripts import classical_gate as gate
from scripts import movement_isolate as isolation
from scripts.movement_runtime import installed
from symphony.movement import READINGS, Movement, revalue
from symphony.score import Attack, Chair
from symphony.transcribe import edition


def synthetic():
    grid = Clock(
        np.array([0.15, 1.65, 3.15, 5.15]),
        np.array([0.0, 3.0, 6.0, 10.0]),
        np.array([0.0, 3.0, 6.0, 10.0]),
        ((3, 4), (3, 4), (4, 4)),
    )
    events = tuple(
        Attack(0.15 + i * 0.5, 0.58 + i * 0.5, 64 + i % 5, Chair(1), 76, 0.8, 0.8, i)
        for i in range(10)
    )
    return grid, events


def test_revalue_preserves_physical_time_and_alternatives():
    grid, _ = synthetic()
    for label, sign in [
        ("regroup", (6, 8)),
        ("original", (3, 4)),
        ("shorter", (3, 8)),
        ("longer", (3, 2)),
    ]:
        change = revalue(grid, label)
        assert np.array_equal(grid.time(grid.bars), change.time(change.bars))
        assert change.meters[0] == sign
    with pytest.raises(ValueError):
        revalue(grid, "oracle")


def test_all_declared_arms_reach_the_same_independent_exports(tmp_path):
    grid, events = synthetic()
    shorter = tuple(replace(e, end=e.end - 0.25) for e in events)
    experiment = Movement({"beat": None, "env": None}, Evidence(events, shorter, events[:6], {}))
    experiment.integrated = ([grid], {})
    experiment.earlier = ([grid], {})
    experiment.local = ([grid], {})
    for name in READINGS:
        draft = experiment.draft(name)
        assert draft.report["choice"] == name and draft.report["review_unit"]
        assert draft.report["review_pulse"]
        expected = {"retimed": shorter, "alternative": events[:6]}.get(name, events)
        assert draft.score.attacks == expected
        report = edition(draft.score, tmp_path / name)
        assert report["written"] == len(expected)
        assert set(report["digests"]) == gate.REQUIRED_EDITION


def test_undeclared_metadata_rejected(tmp_path):
    for key in ("key", "beats_per_bar", "hint", "composer"):
        with pytest.raises(ValueError, match="metadata"):
            gate.guard_settings({key: "example"})


def test_runtime_snapshot_detects_a_changed_module_and_skips_caches(tmp_path):
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "ignored.pyc").write_bytes(b"cache")
    path = tmp_path / "module.py"
    path.write_text("pass")
    one = installed(tmp_path)
    assert list(one) == ["module.py"]
    path.write_text("exit()")
    assert installed(tmp_path) != one


def test_sandbox_does_not_mount_the_host_or_private_bundle(tmp_path):
    args = (
        tmp_path / "lock",
        tmp_path / "a.wav",
        tmp_path / "cache",
        tmp_path / "out",
        "c" * 64,
        "a" * 64,
    )
    cmd = isolation.invocation(tmp_path, ["model.py"], *args)
    assert "--unshare-net" in cmd and "--unshare-pid" in cmd and "--unshare-ipc" in cmd
    assert str(tmp_path) not in cmd and "/work/model.py" in cmd
    with pytest.raises(ValueError, match="Unsafe"):
        isolation.invocation(tmp_path, ["runs/classical/private/x.json"], *args)


def test_failed_launch_still_leaves_original_attempts(tmp_path, monkeypatch):
    metadata = {"device": "cpu", "runtime": {}}
    variants = {k: "outputs/classical/" + k for k in ("one", "two")}
    freeze = {"variants": variants, "settings": metadata}
    wav = tmp_path / isolation.WAVE
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"fixture")
    monkeypatch.setattr(isolation, "verify_freeze", lambda *a: freeze)

    def unavailable(*a):
        raise ImportError("fixture")

    monkeypatch.setattr(isolation, "runtime", unavailable)
    with pytest.raises(ImportError):
        isolation.run(tmp_path, "c" * 64, file_sha256(wav))
    for k, path in variants.items():
        note = json.loads((tmp_path / path / "attempt.json").read_text())
        assert note["audio"] == file_sha256(wav) and note["method"] == k and "failure" in note
    with pytest.raises(FileExistsError):
        isolation.run(tmp_path, "c" * 64, file_sha256(wav))


def test_uncommitted_source_and_untracked_source_are_not_revisions(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "code.py").write_text("pass")
    subprocess.run(["git", "add", "code.py"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    gate.require_committed(tmp_path, ["code.py"])
    (tmp_path / "code.py").write_text("raise OSError()")
    with pytest.raises(ValueError, match="Commit"):
        gate.require_committed(tmp_path, ["code.py"])
    (tmp_path / "new.py").write_text("pass")
    with pytest.raises(ValueError, match="Commit"):
        gate.require_committed(tmp_path, ["new.py"])
