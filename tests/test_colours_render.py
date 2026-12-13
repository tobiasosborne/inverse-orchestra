import json

import numpy as np
import pytest
import soundfile as sf

from experiments.colours.performance import Block
from experiments.provenance import file_sha256
from scripts.colours_render import stream, validated_bank


def test_whole_take_normalization_and_contiguous_chunks(tmp_path):
    path = tmp_path / "test.wav"
    row = {"chair": "S07D01", "voice": "modes/Timpani"}
    chunks = [Block(0, np.full((40, 2), 0.1), {}, (row,)), Block(40, np.full((13, 2), 2.0), {}, ())]
    report = stream(iter(chunks), path, 24000)
    y, rate = sf.read(path)
    assert report["sha256"] == file_sha256(path)
    assert rate == 24000 and y.shape == (53, 2)
    assert report["voices"][0]["player_events"] == 1
    assert y[-1, 0] == pytest.approx(0.89, abs=1e-6)
    assert y[0, 0] == pytest.approx(0.89 / 20, abs=1e-6)
    with pytest.raises(ValueError, match="Incomplete"):
        stream(chunks[::-1], tmp_path / "reverse.wav", 24000)
    with pytest.raises(ValueError, match="Empty"):
        stream([], tmp_path / "none.wav", 24000)


def test_both_model_inputs_must_match_local_seal(tmp_path):
    drums, pitched = tmp_path / "drums.npz", tmp_path / "pitched.npz"
    for path in (drums, pitched):
        path.write_bytes(b"fixture")
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps({"outputs": {str(p): file_sha256(p) for p in (drums, pitched)}}))
    sig = file_sha256(seal)
    assert validated_bank(tmp_path, sig) == [seal, drums, pitched]
    drums.write_bytes(b"unseen")
    with pytest.raises(ValueError, match="changed"):
        validated_bank(tmp_path, sig)
