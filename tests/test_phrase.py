import json

import numpy as np
import pytest

from experiments.bow.transitions import RATE, TIMES, bridge, measure
from experiments.phrase.dynamics import continuous, crps, learn, project, variations
from experiments.phrase.performance import exchange, level_curves
from scripts import phrase_predict as predict


def test_crps_matches_pairwise_formula_and_reduces_to_absolute_error():
    rng = np.random.default_rng(16)
    samples = rng.normal(size=(12, 4, 17))
    actual = rng.normal(size=(4, 17))
    expected = abs(samples - actual).mean(0) - 0.5 * abs(samples[:, None] - samples).mean((0, 1))
    np.testing.assert_allclose(crps(samples, actual), expected)
    np.testing.assert_allclose(crps(samples[:1], actual), abs(samples[0] - actual))
    with pytest.raises(ValueError):
        crps(samples[:0], actual)


def test_adjacent_gestures_preserve_covariance_and_reset_at_breaks():
    rng = np.random.default_rng(81)
    indices = np.r_[1:8, 10:17]
    groups = [
        (indices, rng.normal(size=(14, 12)), rng.normal(size=(14, 3, len(TIMES)))) for _ in range(3)
    ]
    model = learn(groups)
    np.testing.assert_array_equal(model["support"], [42, 36])
    a, b = model["carry"], model["innovation"]
    np.testing.assert_allclose(a.T @ a + b.T @ b, np.eye(len(a)), atol=1e-12)
    iid, phrase = variations(model, indices)
    reset = ~continuous(indices)
    np.testing.assert_array_equal(iid[reset], phrase[reset])
    assert np.linalg.norm(iid[~reset] - phrase[~reset]) > 1e-3
    np.testing.assert_array_equal(variations(model, indices)[1], phrase)
    shape = np.zeros((3, len(TIMES)))
    generated = project(model, shape, phrase[0])
    assert np.min(np.diff(generated[:, 2])) >= -1e-12
    np.testing.assert_array_equal(project(model, shape, phrase[0], 0), np.zeros_like(generated))


def test_batch_preserves_single_gesture_and_physical_measurement():
    t = np.arange(RATE) / RATE
    x = 0.1 * np.sin(2 * np.pi * 440 * t)
    width, center = 2300, RATE // 2
    signals = [x[center - width : center + width], np.cos(2 * np.pi * 391 * t[: width * 2])]
    shape = np.stack(
        [-4 * np.exp(-((TIMES / 0.04) ** 2)), np.sin(TIMES * 40), np.linspace(0, 1, len(TIMES))]
    )
    solo = bridge(x, center, signals, shape, width)
    stacked = exchange(x, center, signals, np.stack([shape] * 3), width)
    for result in stacked:
        np.testing.assert_allclose(solo, result, atol=1e-10)
    x[center - width : center + width] = solo
    centers = np.array([center, RATE // 3])
    np.testing.assert_allclose(
        level_curves(x, centers), measure(x, centers / RATE)[:, 0], atol=1e-9
    )
    with pytest.raises(ValueError):
        level_curves(x, np.array([5]))


def test_held_waveforms_require_whole_panel_seal(tmp_path, monkeypatch):
    monkeypatch.setattr(predict, "ROUND", tmp_path)
    monkeypatch.setattr(predict, "IDS", ("solo",))
    monkeypatch.setattr(predict, "settings", dict)
    frozen = tmp_path / "freeze.json"
    frozen.write_text("{}")
    f = tmp_path / "solo.npz"
    f.write_bytes(b"predicted")
    seal = {"frozen": predict.sha(frozen), "files": {"solo": predict.sha(f)}}
    (tmp_path / "seal.json").write_text(json.dumps(seal))
    predict.verify()
    f.write_bytes(b"overwritten")
    with pytest.raises(ValueError, match="Changed performance"):
        predict.verify()


def test_grade_counts_only_unbroken_links_and_balances_by_work():
    from scripts.phrase_grade import ARMS, DRAWS, metrics, summarize

    truth = np.zeros((4, len(TIMES)))

    def score(penalty):
        forecast = np.broadcast_to(
            truth + np.array([0, 0, 9, 9])[:, None] + penalty, (DRAWS, *truth.shape)
        )
        samples = {k: forecast if k != "context" else forecast[:1] for k in ARMS}
        return metrics(np.array([1, 2, 4, 5]), samples, truth)

    a, b = score(0), score(2)
    assert a["links"] == 2
    assert a["scores"]["phrase"]["delta_crps"] == 0
    assert a["scores"]["phrase"]["iqr"] == 9
    result = summarize([summarize([a, a, a]), summarize([b])])
    assert result["scores"]["context"]["crps"] == 5.5
    assert result["scores"]["phrase"]["crps"] == pytest.approx(5.5)
