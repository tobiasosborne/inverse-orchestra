"""Small score, inference and release controls. No recordings or trained parameters required."""

import hashlib
import io
import json
from dataclasses import asdict, replace
from itertools import product
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
import torch

from experiments.lied import Performance, Singer
from experiments.lied.audio import prepare
from experiments.lied.control import notes_from_track, stabilize
from experiments.lied.decode import Settings, decode, path
from experiments.lied.measure import Reference, count, matches, summarize
from experiments.lied.network import KEYS, VERSION, Reader, save
from experiments.lied.read import posterior
from experiments.provenance import file_sha256
from experiments.singing import FPS, FRAMES, HOP, PITCH_MIN, RATE
from scripts import lied_data


def test_predeclared_split_and_restricted_archive(monkeypatch):
    order = sorted(
        range(1, 25), key=lambda n: hashlib.sha256(f"lied-2026-{n:02}".encode()).digest()
    )
    assert tuple(sorted(order[:13])) == lied_data.TRAIN
    assert tuple(sorted(order[13:17])) == lied_data.DEV
    assert tuple(sorted(order[17:])) == lied_data.TEST
    stream = io.BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("sealed", b"x" * 1000)
        z.writestr("allowed", b"y" * 1000)
        offset = z.getinfo("allowed").header_offset
    data = stream.getvalue()
    first = data.index(b"PK\x01\x02")
    monkeypatch.setattr(lied_data, "SIZE", len(data))
    monkeypatch.setattr(lied_data, "START", first)
    reader = lied_data.Member(data[first:])
    reader.ranges.append((offset, first, data[offset:first]))
    with ZipFile(reader) as z:
        assert z.read("allowed") == b"y" * 1000
        with pytest.raises(OSError):
            z.read("sealed")


def test_matching_does_not_consume_a_repeated_attack_twice():
    ref = np.array([[0, 0.18, 60], [0.12, 0.33, 60], [0.60, 1.8, 62]])
    pred = np.array([[0.09, 0.24, 60, 0.8], [0.59, 2.1, 62, 0.9]])
    assert matches(ref, pred) == 2
    assert matches(ref, pred, offset=True) == 1
    assert matches(ref, pred, 0.05) == 2
    assert matches(ref, pred + np.array([0, 0, 12, 0])) == 0
    assert matches(ref, np.vstack((pred, [0.01, 0.07, 60, 0.4]))) == 3
    assert matches(ref, np.empty((0, 4))) == 0


def test_frame_ownership_and_composition_weight(tmp_path):
    file = tmp_path / "instrument.csv"
    file.write_text(
        'start;end;pitch;pitchclass;instrument\n0;.20;60;0;"voice"\n'
        '.08;.24;64;4;"voice"\n.08;.12;63;3;"voice"\n0;.40;40;4;"piano"\n'
    )
    ref = Reference.load(file)
    gold, keys = ref.frames(10)
    np.testing.assert_array_equal(gold, [60, 60, 63, 64, 64, 64, 0, 0, 0, 0])
    assert keys.all()
    empty = np.empty((0, 4))
    correct = count(ref, gold, empty)
    bad = count(ref, np.ones(10) * 48, empty)
    assert bad["correct"] == 0 and bad["piano_false"] == 4
    stats = summarize(
        [
            {"song": n, "performance": "a", "counts": row}
            for n, row in [(1, correct), (1, correct), (2, bad)]
        ]
    )
    assert stats["macro"]["pitch_f1"] == 0.5
    assert stats["macro"]["attack_f1"] == 0


def fake_evidence(n):
    p = np.zeros((1 + 3 * KEYS, n), np.float32)
    p[0] = 1
    return p


def test_repeat_peak_attacks_and_exact_frame_support():
    p = fake_evidence(25)
    k = 60 - PITCH_MIN + 1
    p[0, 4:] = 0.002
    p[k, 4:] = 0.998
    p[k + KEYS, 4] = 0.9
    p[k + KEYS, 15] = 0.84
    cfg = Settings()
    pitch, notes = decode(p, cfg, 0.991)
    np.testing.assert_allclose(notes[:, 0], [4 / FPS, 15 / FPS])
    assert notes[-1, 1] == 0.991
    result = Performance(pitch, 1 - p[0], notes)
    result.validate(0.991)
    with pytest.raises(ValueError):
        replace(result, pitch=pitch + 1).validate(0.991)
    assert len(decode(p, replace(cfg, attack=0))[1]) == 1
    assert decode(fake_evidence(2), cfg)[1].shape == (0, 4)
    with pytest.raises(ValueError):
        Settings(minimum=0)


def test_duration_path_agrees_with_exhaustive_search():
    # A two-state path is exactly enumerable on six frames.
    p = fake_evidence(6)
    p[0] = [0.99, 0.92, 0.16, 0.01, 0.3, 0.85]
    p[1] = 1 - p[0]
    cfg = Settings(minimum=2, off=0, attack=0, change=0.3, release=0.4)

    def score(states):
        bounds = np.r_[0, np.flatnonzero(np.diff(states)) + 1, len(states)]
        if min(np.diff(bounds)) < 2:
            return -np.inf
        onset = sum(cfg.change if states[i] else cfg.release for i in bounds[1:-1])
        return sum(np.log(p[s, i]) for i, s in enumerate(states)) - onset

    best = max(product(range(2), repeat=6), key=score)
    got = tuple(k for a, b, k in path(p, cfg) for _ in range(b - a))
    assert got == best


def test_baseline_smoothing_and_silence():
    raw = np.array([[0.99] * 60, [60.36, 59.72] * 30], np.float32)
    smooth = stabilize(raw, 3)
    np.testing.assert_array_equal(smooth[1], 60)
    assert notes_from_track(smooth, 0.7).shape == (1, 4)
    assert not len(notes_from_track(raw, 1.0))
    with pytest.raises(ValueError):
        prepare([np.nan], 16000)
    with pytest.raises(ValueError):
        prepare([], 44100)
    with pytest.raises(ValueError):
        prepare([1], 44100.5)


def test_anonymous_window_stitching_is_batch_invariant():
    class Fixed:
        def __call__(self, wave):
            shape = (len(wave), KEYS + 1, FRAMES)
            logits = torch.zeros(shape)
            logits[:, 8] = wave[:, ::HOP]
            return logits, logits, logits[:, 1:]

    raw = np.linspace(0.1, 1, 13 * 22050 + 149, dtype=np.float32)
    wave, n = prepare(np.stack((raw, raw), axis=1), 22050)
    assert n == 326
    for batch in (1, 5):
        data = posterior([Fixed()], wave, n, "cpu", batch=batch)
        expected = np.exp(wave[::HOP]) / (KEYS + np.exp(wave[::HOP]))
        np.testing.assert_allclose(data[8], expected, atol=1e-6)


def test_bundle_fails_closed_and_silence_is_empty(tmp_path):
    target = tmp_path / "a.npz"
    save(Reader(), target)
    config = {
        "models": {"a.npz": file_sha256(target)},
        "version": VERSION,
        "rate": RATE,
        "decoder": asdict(Settings()),
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(config))
    digest = file_sha256(path)
    with pytest.raises(ValueError):
        Singer(tmp_path, "0" * 64)
    singer = Singer(tmp_path, digest)
    answer = singer.listen(np.zeros((250, 2)), 24000)
    assert not answer.notes.size and not answer.pitch.any()
    with target.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        Singer(tmp_path, digest)


def test_hash_only_audit_rejects_lost_prediction(tmp_path, monkeypatch):
    from pathlib import Path

    import soundfile as sf

    from experiments.provenance import begin_run
    from scripts.lied_grade import METHODS, audit

    monkeypatch.chdir(tmp_path)
    root = Path("inputs")
    (root / "wav").mkdir(parents=True)
    dest = Path("outputs")
    files = []
    for i in range(14):
        path = root / "active.wav"
        sf.write(path, np.zeros(1500 + i), 16000)
        files.append(root / "wav" / (file_sha256(path) + ".wav"))
        path.rename(files[-1])
    run = begin_run(tmp_path, dest, inputs=files, output_dirs=[dest / "estimates"])
    (dest / "estimates").mkdir()
    for i, wave in enumerate(files):
        duration = 1500 + i
        data = {"sample_rate": 16000, "samples": duration}
        for name in METHODS:
            data[name + "_pitch"] = np.zeros(3)
            data[name + "_presence"] = np.zeros(3)
            data[name + "_notes"] = np.empty((0, 4))
        target = dest / "estimates" / (wave.stem + ".npz")
        np.savez(target, **data)
    seal = run.seal()
    result, support = audit(dest, seal, root)
    assert len(result) == len(support) == 14
    assert all(row == [3, 0] for row in support.values())
    target.unlink()
    with pytest.raises(ValueError):
        audit(dest, seal, root)
