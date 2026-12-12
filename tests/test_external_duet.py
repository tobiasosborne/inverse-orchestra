"""Small synthetic fixtures for the external MusicNet protocol. No models or downloads."""

import io
import json

import numpy as np
import pytest
import soundfile as sf

from scripts import external_duet as run
from scripts import external_duet_grade as grade
from scripts.duet_data import dump, sha
from scripts.duet_metrics import summary


def test_prefix_is_sample_exact_and_anonymous(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "SECONDS", 1)
    audio = np.linspace(-1, 1, 2 * run.SR, dtype=np.float32)
    a, b = tmp_path / "source.wav", tmp_path / "alternate.wav"
    sf.write(a, audio, run.SR, subtype="FLOAT")
    sf.write(b, audio[: run.SR], run.SR, subtype="FLOAT")
    assert run.waveform(a) == run.waveform(b)
    decoded, sr = sf.read(io.BytesIO(run.waveform(a)), dtype="float32")
    assert sr == run.SR
    np.testing.assert_array_equal(decoded, audio[: run.SR])
    sf.write(a, audio[:800], run.SR, subtype="FLOAT")
    with pytest.raises(ValueError, match="Invalid mono prefix"):
        run.waveform(a)


def test_reference_and_prediction_windows(tmp_path):
    end = run.SR * run.SECONDS
    labels = tmp_path / "toy.csv"
    labels.write_text(
        "start_time,end_time,instrument,note\n"
        "-1,1,1,60\n"
        "0,4410,1,60\n"
        f"{end - 1},{end + 3},41,80\n"
        f"{end},{end + 2},41,81\n"
    )
    ref = grade.reference(labels)
    np.testing.assert_allclose(ref, [[0, 0.1, 60, 0], [40 - 1 / run.SR, 40, 80, 1]])
    raw = np.array([[-0.1, 0, 70, 0], [0, 0.1, 60, 0], [39.99, 50, 80, 1], [40, 41, 81, 1]])
    est = grade.window(raw)
    assert est.shape == ref.shape
    assert raw[2, 1] == 50 and est[1, 1] == 40
    assert grade.evaluate(ref, est)["release"]["f1"] == 1
    labels.write_text("start_time,end_time,instrument,note\n0,100,42,66\n")
    with pytest.raises(ValueError, match="instrument 42"):
        grade.reference(labels)


def test_nested_recording_movement_work_weights():
    def row(work, move, correct):
        scores = {"fusion": {"player": summary(correct, 1, 1)}}
        return {"work": work, "movement": move, "scores": scores}

    entries = [row("A", 1, 0), row("A", 1, 1), row("A", 2, 0), row("B", 1, 1)]
    values = grade.average(entries, "fusion", "player")
    assert values["by_work"] == {"A": 0.25, "B": 1.0}
    assert values["mean"] == 0.625
    assert values["recording_mean"] == 0.5
    assert values["pooled"] == summary(2, 4, 4)
    cmp = grade.paired(values["by_work"], {"B": 0.75, "A": 0.0})
    assert cmp["delta"] == 0.25
    assert cmp["interval"] == [0.25, 0.25]
    assert cmp["wins"] == 2


def test_grading_checks_seal_before_fetch_and_protects_first_result(tmp_path, monkeypatch):
    out = tmp_path / "outputs"
    for module in (run, grade):
        monkeypatch.setattr(module, "OUT", out)
        monkeypatch.setattr(module, "ROOT", tmp_path)
    frozen = {"panel": {"audio": {"id": "2628"}}}
    monkeypatch.setattr(run, "manifest", lambda: frozen)
    monkeypatch.setattr(grade, "catalogue", lambda: {"2628": {"work": "A", "movement": 1}})
    dump(out / "freeze.json", frozen)
    pred = out / "predictions" / "audio.npz"
    pred.parent.mkdir()
    np.savez(pred, sha256="audio", **{m: [[0, 0.1, 60, 0]] for m in run.METHODS})
    original = pred.read_bytes()
    seal = {"freeze": sha(out / "freeze.json"), "files": {"audio": sha(pred)}, "failed": {}}
    dump(out / "seal.json", seal)
    requested = []

    def fixture(url, target):
        requested.append(url)
        if not target.exists():
            target.write_text("start_time,end_time,instrument,note\n0,4410,1,60\n")
        return target

    monkeypatch.setattr(grade, "download", fixture)
    pred.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Predictions changed"):
        grade.grade()
    assert not requested
    assert not (tmp_path / "grading").exists()

    pred.write_bytes(original)
    grade.grade()
    results = out / "results.json"
    assert requested[0].endswith("/data/test/2628.csv")
    assert json.loads(results.read_text())["overall"]["fusion"]["player"]["mean"] == 1
    digest = sha(results)
    grade.grade()
    (tmp_path / "grading/2628.csv").write_text("start_time,end_time,instrument,note\n0,4410,1,61\n")
    with pytest.raises(ValueError, match="Results changed"):
        grade.grade()
    assert sha(results) == digest


def test_post_grade_diagnostics_distinguish_recovery_from_synchronous_pairs():
    from scripts.external_duet_audit import inspect, opening_peak

    truth = np.array([[1, 2, 60, 0], [1, 2, 60, 1]])
    pred = np.array([[0.92, 1.42, 60, 0], [1.08, 2.08, 60, 1]])
    assert grade.evaluate(truth, pred)["unisons"]["correct"] == 1
    correct, proposed, total, ratios = inspect(truth, pred)
    assert (correct, proposed, total) == (0, 0, 1)
    np.testing.assert_allclose(ratios, [0.5])
    assert inspect(truth, truth) == (1, 1, 1, [1.0])
    tone = np.sin(np.arange(run.SR) * (2 * np.pi * 392 / run.SR))
    assert opening_peak(tone, run.SR) == 392
