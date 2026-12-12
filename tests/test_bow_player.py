import numpy as np
import pytest
import soundfile as sf

from scripts import bow_listen


def test_chart_is_optional_and_stems_must_align(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert bow_listen.experiment_results() is None
    monkeypatch.setattr(bow_listen.subprocess, "check_output", lambda *a, **k: b"preview")
    for name in ("piano", "old-solo", "new-solo"):
        sf.write(tmp_path / (name + ".wav"), np.zeros((4410, 2)), 44100)
    tracks, seconds = bow_listen.media(tmp_path)
    assert len(tracks) == 3 and seconds == 0.1
    sf.write(tmp_path / "piano.wav", np.zeros((4411, 2)), 44100)
    with pytest.raises(ValueError, match="Unaligned"):
        bow_listen.media(tmp_path)
