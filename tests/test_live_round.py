"""Asset-free checks of the offline worker and the fixed-attack comparison."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.provenance import file_sha256
from scripts import live_listen as reader
from scripts.anonymous_audio import invocation
from scripts.beethoven_grade import read_musicxml
from scripts.live_round import BANK, MODEL, sources
from symphony.score import Score


def test_primary_has_no_section_or_catalogue_access():
    primary = set(sources("ungrouped"))
    assisted = set(sources("supplied"))
    assert not {MODEL, BANK} & primary and {MODEL, BANK} <= assisted
    assert not any("grouper" in str(path) for path in primary)
    assert reader.WEIGHTS in primary
    assert {Path("weights/final0.ckpt"), Path("weights/dettato/model.safetensors")} <= primary
    assert assisted == set(sources("withheld"))
    for name in primary | assisted:
        assert not any(k in str(name) for k in ("grade", "catalogue", "benchmarks", "acquire"))


def test_mounts_do_not_alias_sources_or_show_the_workspace(tmp_path):
    module = Path("worker.py")
    (tmp_path / module).write_text("pass")
    output = tmp_path / "output"
    output.mkdir()
    audio = tmp_path / "take.wav"
    audio.write_bytes(b"fixture")
    bindings = {"read": {"mix.wav": audio}, "write": {"out": output}, "module": "worker"}
    args = invocation(tmp_path, [module], **bindings)
    assert str(tmp_path) not in args
    for name in ("--unshare-net", "--unshare-pid", "--unshare-ipc", "--clearenv", "--cap-drop"):
        assert name in args
    with pytest.raises(ValueError, match="Overlapping"):
        invocation(tmp_path, [module], **(bindings | {"write": {"mix.wav": output}}))
    with pytest.raises(ValueError, match="relative"):
        invocation(tmp_path, [module], **(bindings | {"write": {"../secret": output}}))
    with pytest.raises(ValueError, match="aliases"):
        invocation(tmp_path, [module], **(bindings | {"read": {"other": output}}))
    (output / "existing").touch()
    with pytest.raises(ValueError, match="empty"):
        invocation(tmp_path, [module], **bindings)


def test_one_pitch_performance_two_independent_exports(tmp_path, monkeypatch):
    x = tmp_path / "x.wav"
    x.write_bytes(b"fake")
    key = file_sha256(x)
    out = tmp_path / "fresh"
    out.mkdir()
    notes = np.array([[0.01, 0.48, 60], [0.5, 0.95, 62], [1.0, 1.45, 64], [1.50, 1.9, 65]])
    env = np.ones(101)
    attacks = reader.pitch_attacks(notes, env)
    d = {"env": env, "beat": np.zeros((2, 101)), "notes": notes}

    def fake(path, digest, roster):
        assert digest == key and roster is None
        return d, attacks, {}

    def clock(length):
        p = np.array([0.0, length])
        return Clock(np.array([0.0, 2.0]), p, p, ((int(length), 4),))

    monkeypatch.setattr(reader, "clocks", lambda *a: [clock(4)])
    monkeypatch.setattr(
        reader, "rank", lambda *args, **kw: [SimpleNamespace(clock=clock(2), terms={}, pauses=())]
    )
    reader.infer_one(x, key, None, fake, None, out)
    frozen = file_sha256(out / "attacks.json")
    for mode in reader.ARMS:
        receipt = json.loads((out / f"{mode}.json").read_bytes())
        assert receipt["attacks_sha256"] == frozen
        assert Score.load(out / mode / "ledger.json").attacks == attacks
        printed = read_musicxml(out / receipt["musicxml"], receipt["part_map"], concert_pitch=True)
        assert len(printed.parts) == 1
    assert file_sha256(out / "original/concert.musicxml") != file_sha256(
        out / "ranked/concert.musicxml"
    )
    with pytest.raises(ValueError, match="new output"):
        reader.infer_one(x, key, None, fake, None, out)


def test_failure_retains_the_first_arm_and_its_ledger(tmp_path):
    reader.dump(tmp_path / "attacks.json", {"attacks": []})
    reader.dump(tmp_path / "original.json", {"failure": "first"})
    reader.fail_remaining(tmp_path, "hardware")
    reader.fail_remaining(tmp_path, "retry")
    assert json.loads((tmp_path / "original.json").read_text())["failure"] == "first"
    assert json.loads((tmp_path / "ranked.json").read_text())["failure"] == "hardware"


def test_dynamic_source_expansion_rejected_even_without_an_import(monkeypatch):
    from scripts import live_round

    files = live_round.mounts()
    spec = {
        "settings": {"sources": files},
        "inputs": {p for paths in files.values() for p in paths},
    }
    assert live_round.checked_mounts(spec) == files
    monkeypatch.setattr(live_round, "sources", lambda m: [*files[m], "runs/admin.py"])
    with pytest.raises(ValueError, match="source list"):
        live_round.checked_mounts(spec)
