"""Synthetic, unrelated inputs exercise the blind test's one-way gates."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.classical_gate import freeze, record_write, seal, verify_freeze, verify_seal


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def setup_workspace(tmp_path):
    for folder in ("src", "runs/classical/input", "runs/classical/private", "outputs/classical"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "src/model.py").write_text("pass\n")
    plan = {
        "inputs": ["src/model.py"],
        "variants": {
            "primary": "outputs/classical/primary",
            "control": "outputs/classical/control",
        },
        "settings": {
            "information_budget": "audio-only",
            "device": "cpu",
            "workers": 1,
            "primary_variant": "primary",
            "revision": "synthetic-fixture",
        },
    }
    return tmp_path, plan


def fake_receipt(root, frozen):
    private = root / "runs/classical/private"
    private.mkdir(parents=True, exist_ok=True)
    source = private / "source.json"
    source.write_text("synthetic source")
    raw = private / "audio-source.mp3"
    raw.write_bytes(b"synthetic raw")
    source_sha = digest(source)
    receipt_sha = record_write(
        private / "acquisition.json",
        {
            "format": "classical-acquisition/1",
            "source_manifest_path": "runs/classical/private/source.json",
            "source_manifest_sha256": source_sha,
            "original_sha256": digest(raw),
            "model_freeze_sha256": frozen,
            "anonymous_audio_sha256": digest(root / "runs/classical/input/audio.wav"),
        },
    )
    return {
        "acquisition_path": "runs/classical/private/acquisition.json",
        "acquisition_digest": receipt_sha,
        "source_digest": source_sha,
    }


def write_predictions(root):
    (root / "runs/classical/input/audio.wav").write_bytes(b"anonymous fixture audio")
    primary = root / "outputs/classical/primary"
    primary.mkdir()
    hashes = {}
    for name in ("concert.musicxml", "score.mid", "ledger.json", "notes.csv"):
        p = primary / name
        p.write_bytes(("synthetic " + name).encode())
        hashes[name] = digest(p)
    audio_sha = digest(root / "runs/classical/input/audio.wav")
    (primary / "attempt.json").write_text(
        json.dumps({"digests": hashes, "audio": audio_sha, "method": "primary"})
    )
    control = root / "outputs/classical/control"
    control.mkdir()
    (control / "attempt.json").write_text(
        json.dumps({"failure": "synthetic failure", "audio": audio_sha, "method": "control"})
    )


def test_first_prediction_seal_covers_failures_and_rejects_tampering(setup_workspace):
    root, plan = setup_workspace
    frozen = freeze(root, plan, "runs/classical/model.json")
    assert (
        verify_freeze(root, "runs/classical/model.json", frozen)["settings"]["information_budget"]
        == "audio-only"
    )
    write_predictions(root)
    provenance = fake_receipt(root, frozen)
    wave = "runs/classical/input/audio.wav"
    sealed = seal(
        root,
        "runs/classical/model.json",
        frozen,
        wave,
        digest(root / wave),
        "runs/classical/seal.json",
        **provenance,
    )
    result = verify_seal(root, "runs/classical/seal.json", sealed)
    assert result["variants"]["primary"]["status"] == "success"
    assert result["variants"]["control"]["status"] == "failure"
    with pytest.raises(FileExistsError):
        seal(
            root,
            "runs/classical/model.json",
            frozen,
            wave,
            digest(root / wave),
            "runs/classical/seal.json",
            **provenance,
        )
    (root / "outputs/classical/primary/notes.csv").write_text("tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_seal(root, "runs/classical/seal.json", sealed)


def test_reference_and_target_metadata_are_blocked_before_sealing(setup_workspace):
    root, plan = setup_workspace
    plan["settings"]["meter"] = "example"
    with pytest.raises(ValueError, match="metadata"):
        freeze(root, plan, "runs/classical/model.json")
    del plan["settings"]["meter"]
    frozen = freeze(root, plan, "runs/classical/model.json")
    write_predictions(root)
    provenance = fake_receipt(root, frozen)
    forbidden = root / "runs/classical/private/reference"
    forbidden.mkdir()
    (forbidden / "synthetic.txt").write_text("unrelated fixture")
    wave = "runs/classical/input/audio.wav"
    with pytest.raises(ValueError, match="Reference files"):
        seal(
            root,
            "runs/classical/model.json",
            frozen,
            wave,
            digest(root / wave),
            "runs/classical/seal.json",
            **provenance,
        )


def test_frozen_code_private_paths_and_prediction_symlinks(setup_workspace):
    root, plan = setup_workspace
    secret = root / "runs/classical/private/source.json"
    secret.write_text("{}")
    plan["inputs"].append("runs/classical/private/source.json")
    with pytest.raises(ValueError, match="Private"):
        freeze(root, plan, "runs/classical/model.json")
    plan["inputs"].pop()
    frozen = freeze(root, plan, "runs/classical/model.json")
    (root / "src/model.py").write_text("changed")
    with pytest.raises(ValueError, match="Frozen inference file"):
        verify_freeze(root, "runs/classical/model.json", frozen)


def test_freeze_accepts_predeclared_cuda_and_positive_workers(setup_workspace):
    root, plan = setup_workspace
    plan["settings"]["device"] = "cuda"
    plan["settings"]["workers"] = 6
    frozen = freeze(root, plan, "runs/classical/model.json")
    assert verify_freeze(root, "runs/classical/model.json", frozen)["settings"]["device"] == "cuda"
    other = dict(plan, settings={**plan["settings"], "workers": 0})
    with pytest.raises(ValueError, match="positive worker"):
        freeze(root, other, "runs/classical/invalid.json")


def test_seal_binds_source_receipt_and_original_audio(setup_workspace):
    root, plan = setup_workspace
    frozen = freeze(root, plan, "runs/classical/model.json")
    write_predictions(root)
    provenance = fake_receipt(root, frozen)
    wave = "runs/classical/input/audio.wav"
    wrong = {**provenance, "source_digest": "0" * 64}
    with pytest.raises(ValueError, match="not bound"):
        seal(
            root,
            "runs/classical/model.json",
            frozen,
            wave,
            digest(root / wave),
            "runs/classical/seal.json",
            **wrong,
        )
    sealed = seal(
        root,
        "runs/classical/model.json",
        frozen,
        wave,
        digest(root / wave),
        "runs/classical/seal.json",
        **provenance,
    )
    (root / "runs/classical/private/audio-source.mp3").write_bytes(b"changed source")
    with pytest.raises(ValueError, match="Original acquired recording changed"):
        verify_seal(root, "runs/classical/seal.json", sealed)


def test_model_freeze_refuses_already_acquired_audio_or_reference(setup_workspace):
    root, plan = setup_workspace
    audio = root / "runs/classical/input/audio.wav"
    audio.write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="input is already present"):
        freeze(root, plan, "runs/classical/model.json")
    audio.unlink()
    reference = root / "runs/classical/private/reference"
    reference.mkdir()
    (reference / "fixture.txt").write_text("synthetic")
    with pytest.raises(ValueError, match="Reference files"):
        freeze(root, plan, "runs/classical/model.json")


def test_seal_rejects_prediction_artifact_symlinks(setup_workspace):
    root, plan = setup_workspace
    frozen = freeze(root, plan, "runs/classical/model.json")
    write_predictions(root)
    provenance = fake_receipt(root, frozen)
    artifact = root / "outputs/classical/primary/score.mid"
    artifact.unlink()
    artifact.symlink_to(root / "src/model.py")
    wave = "runs/classical/input/audio.wav"
    with pytest.raises(ValueError, match="symlinks"):
        seal(
            root,
            "runs/classical/model.json",
            frozen,
            wave,
            digest(root / wave),
            "runs/classical/seal.json",
            **provenance,
        )


def test_frozen_revision_must_match_workspace_git_head(setup_workspace, monkeypatch):
    root, plan = setup_workspace
    (root / ".git").mkdir()
    monkeypatch.setattr(
        "scripts.classical_gate.subprocess.check_output", lambda *_args, **_kwargs: "a" * 40 + "\n"
    )
    plan["settings"]["revision"] = "b" * 40
    with pytest.raises(ValueError, match="current Git commit"):
        freeze(root, plan, "runs/classical/model.json")
    plan["settings"]["revision"] = "a" * 40
    frozen = freeze(root, plan, "runs/classical/model.json")
    assert (
        verify_freeze(root, "runs/classical/model.json", frozen)["git_head_at_freeze"] == "a" * 40
    )
