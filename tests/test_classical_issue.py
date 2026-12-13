"""Test the actual edition writer using an original synthetic score."""

import hashlib

import numpy as np

from experiments.conductor import Clock
from orchestra.parts import REF_NAMES
from scripts.classical_gate import freeze, record_write, seal, verify_seal
from scripts.classical_issue import issue
from symphony.quantize import arrange
from symphony.score import Attack, Chair


def test_edition_attempt_and_failed_variant_are_sealed(tmp_path):
    for folder in ("src", "runs/classical/input", "outputs/classical"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    (tmp_path / "src/model.py").write_text("pass\n")
    audio = tmp_path / "runs/classical/input/audio.wav"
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
    frozen = freeze(tmp_path, plan, "runs/classical/freeze.json")
    audio.write_bytes(b"synthetic")
    audio_sha = hashlib.sha256(audio.read_bytes()).hexdigest()
    clock = Clock(
        times=np.array([0.0, 1.0, 2.0]),
        quarters=np.array([0.0, 1.0, 2.0]),
        bars=np.array([0.0, 2.0]),
        meters=((2, 4),),
    )
    attacks = (Attack(0.1, 0.6, 60, Chair(REF_NAMES["Violin"]), 80, 0.9, 0.9),)
    result = issue(
        tmp_path,
        "runs/classical/freeze.json",
        frozen,
        "runs/classical/input/audio.wav",
        audio_sha,
        "primary",
        lambda: arrange(attacks, clock),
    )
    assert result["status"] == "success"

    def fail():
        raise RuntimeError("synthetic failure")

    result = issue(
        tmp_path,
        "runs/classical/freeze.json",
        frozen,
        "runs/classical/input/audio.wav",
        audio_sha,
        "control",
        fail,
    )
    assert result["status"] == "failure"
    private = tmp_path / "runs/classical/private"
    private.mkdir(parents=True, exist_ok=True)
    source = private / "source.json"
    source.write_text("synthetic source")
    raw = private / "audio-source.mp3"
    raw.write_bytes(b"synthetic raw")
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    receipt_sha = record_write(
        private / "acquisition.json",
        {
            "format": "classical-acquisition/1",
            "source_manifest_path": "runs/classical/private/source.json",
            "source_manifest_sha256": source_sha,
            "original_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "model_freeze_sha256": frozen,
            "anonymous_audio_sha256": audio_sha,
        },
    )
    sealed = seal(
        tmp_path,
        "runs/classical/freeze.json",
        frozen,
        "runs/classical/input/audio.wav",
        audio_sha,
        "runs/classical/seal.json",
        acquisition_path="runs/classical/private/acquisition.json",
        acquisition_digest=receipt_sha,
        source_digest=source_sha,
    )
    assert (
        verify_seal(tmp_path, "runs/classical/seal.json", sealed)["variants"]["control"]["status"]
        == "failure"
    )
