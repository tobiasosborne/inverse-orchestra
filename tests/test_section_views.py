import numpy as np

from experiments.sections.views import KEYS, map_back


def test_reverse_pitch_shift_and_disjoint_chunk_ownership():
    m = np.zeros((5, 12))
    m[:, :3] = [[0, 0.5, 62], [1, 1.1, 62], [2, 2.1, 62], [3, 4, 62], [1, 1.3, 21]]
    raw = {k: np.arange(5) for k in KEYS}
    raw["meta"] = m
    first = map_back(raw, 2, 3, 4, 5, 6.35)
    rest = map_back(raw, 2, 3, 5, 7, 6.35)
    assert first["prob"].tolist() == [1]
    assert rest["repair"].tolist() == [2, 3]
    assert rest["meta"][1, 1] == 6.35
    assert np.all(rest["meta"][:, 2] == 60)
    assert raw["meta"][1, 2] == 62


def test_seam_preserves_attacks_when_estimated_onsets_cross_in_both_directions():
    from experiments.sections.views import WINDOW, stitch

    def block(t, p):
        a = np.zeros((len(t), 12))
        a[:, 0] = np.array(t) + WINDOW
        a[:, 1] = a[:, 0] + 0.1
        a[:, 2] = p
        return {k: a if k == "meta" else np.arange(len(t)) for k in KEYS}

    a = block([-0.08, 0.01, -0.02], [64, 64, 69])
    b = block([-0.078, -0.01, 0.02], [64, 64, 69])
    result = stitch([a, b])
    assert sorted(result["meta"][:, 2].astype(int).tolist()) == [64, 64, 69]
    assert np.all(np.diff(result["meta"][:, 0]) >= 0)


def test_no_stereo_votes_for_a_mono_signal(tmp_path):
    import soundfile as sf

    from experiments.sections.views import STEREO, alternate

    main = {k: np.zeros((1, 12)) for k in KEYS}
    main.update(tuning=[1], instruments=["violin"], sha256="key", seconds=1.0)
    path = tmp_path / "mono.wav"
    for channels in (1, 2):
        sf.write(path, np.ones((1000, channels)) * 0.1, 16000)
        for view in STEREO:
            assert not len(alternate(None, path, main, view)["meta"])


def test_audio_replacement_during_inference_publishes_no_cache(tmp_path):
    import hashlib

    import pytest

    from experiments.provenance.cache import AudioCache
    from experiments.sections.views import PRIMARY, Views

    audio = tmp_path / "test.wav"
    audio.write_bytes(b"first")
    src = tmp_path / "producer.py"
    src.write_bytes(b"first")
    cache = AudioCache(tmp_path, "test-cache", weights=[], source=[src], schema="first")
    key = cache.key(audio)
    model = Views.__new__(Views)
    model.banks = {PRIMARY: cache}

    class Listener:
        def extract(self, path, output):
            audio.write_bytes(b"replaced")
            np.savez(output, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    with pytest.raises(ValueError, match="Audio changed"):
        model.observe(audio, Listener())
    assert cache.load(key) is None
