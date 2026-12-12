import numpy as np
import pytest
import torch

from experiments.bow.analysis import RATE
from experiments.bow.network import Envelope
from experiments.bow.play import Performer
from experiments.bow.transitions import (
    TIMES,
    eligible,
    estimate,
    examples,
    features,
    fit,
    measure,
    render,
)
from scripts.transition_grade import paired, subset
from scripts.transition_predict import trace_from_notes


def phrase():
    notes = np.array([[0.15, 0.42, 69], [0.42, 0.65, 71], [0.65, 0.90, 71], [1.22, 1.52, 69]])
    t = np.arange(2 * RATE) / RATE
    phase = np.cumsum(440 * 2 ** (2 * ((t >= 0.42) & (t < 0.90)) / 12)) * 2 * np.pi / RATE
    y = 0.12 * np.sin(phase) * (1 - 0.68 * np.exp(-(((t - 0.65) / 0.025) ** 2)))
    return notes, y


def test_repetition_rest_and_overlapping_stops():
    notes, y = phrase()
    assert eligible(notes).tolist() == [1, 2]
    stacked = np.insert(notes, 1, [0.39, 0.51, 74], axis=0)
    assert 2 not in eligible(stacked)
    assert not eligible(notes[-2:]).size
    with pytest.raises(ValueError, match="Unsorted"):
        eligible(notes[::-1])
    target = measure(y, notes[[1, 2], 0])
    np.testing.assert_allclose(measure(y * 0.1, notes[[1, 2], 0]), target, atol=1e-5)
    assert target[1, 0, 18] < target[0, 0, 18] - 5
    with pytest.raises(ValueError):
        measure(y, np.array([0.01]))


def test_transition_learning_keeps_repeated_attack():
    notes, y = phrase()
    group = examples(y, notes)
    model = fit([group] * 30)
    step = estimate(model, features(notes, 1))
    repeated = estimate(model, features(notes, 2))
    assert repeated[0][18] < step[0][18] - 4
    for v in [step, repeated]:
        assert np.all(np.diff(v[2]) >= -1e-10)
        assert v[2][0] < 0.001 and v[2][-1] > 0.999
    for a, b in zip(
        estimate(model, features(notes, 1), True),
        estimate(model, features(notes, 2), True),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)


def test_same_draws_and_sample_exact_outside_joins():
    notes, y = phrase()
    torch.manual_seed(71)
    torch.set_num_threads(1)
    motions = {
        "meta": np.array([[69.0, 0.25, 0]]),
        "curves": np.zeros((25, 2)),
        "index": np.array([0, 25]),
        "residual": np.eye(40),
    }
    player = Performer(Envelope().eval(), motions, np.zeros(40))
    bank = fit([examples(y, notes)])
    trace = trace_from_notes(notes)
    original, used = player.play(trace, len(y))
    sounds, report, chosen = render(player, notes, trace, len(y), bank)
    assert used == chosen
    np.testing.assert_array_equal(sounds["original"], original)
    edited = np.zeros(len(y), bool)
    for _, center, width in report:
        edited[center - width : center + width] = True
    assert len(report) == 2
    for key in ("common", "context"):
        assert np.isfinite(sounds[key]).all()
        np.testing.assert_array_equal(sounds[key][~edited], original[~edited])
        assert np.max(abs(sounds[key][edited] - original[edited])) > 0.01
    np.testing.assert_array_equal(sounds["context"][RATE:], original[RATE:])


def test_paired_score_counts_tracks_not_frames():
    result = paired([3.0, 2.0, 1.0], [2.0, 2.0, 3.0])
    assert result["wins"] == result["ties"] == result["losses"] == 1
    assert result["reduction"] == pytest.approx(-1 / 3)
    sample = np.zeros((1, 3, len(TIMES)))
    controls = {k: sample for k in ("original", "common", "context")}
    repeat = subset(sample, controls, np.array([True]), np.array([0]))
    assert repeat["scores"]["original"]["handoff_mae"] is None


def test_midi_uses_written_silence_instead_of_artificial_release():
    from scripts.transition_play import nominal

    events = [(0, 0, 0.5, 67, 75), (0, 0.5, 1, 69, 75), (0, 1.5, 2, 65, 68)]
    line = [{"beat": a, "pitch": p, "start": a + 0.4, "hold": 0.46} for _, a, b, p, v in events]
    score = nominal(events, line)
    assert score[0, 1] == score[1, 0] and score[1, 1] < score[2, 0]
    assert eligible(score).tolist() == [1]


def test_level_spread_is_not_a_mean_error():
    from scripts.transition_spread import middle

    rows = np.zeros((5, 3, len(TIMES)))
    rows[:, 0, TIMES == 0] = np.array([-6, -5, -1, 2, 3])[:, None]
    score = middle(rows)
    assert score["median"] == -1 and score["iqr"] == 7
    assert score["below_minus_four_db"] == 0.4


def test_listening_page_rejects_misaligned_tracks(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    import soundfile as sf

    from scripts import transition_listen

    monkeypatch.setattr(
        transition_listen.subprocess, "run", lambda cmd, check: Path(cmd[-1]).write_bytes(b"mp3")
    )
    (tmp_path / "report.json").write_text(
        json.dumps({"melody": [[65, 0.1, 0.2], [67, 0.3, 0.2]], "joins": [[1, 13230, 2000]]})
    )
    for stem in ("piano", "original-solo", "common-solo", "context-solo"):
        sf.write(tmp_path / (stem + ".wav"), np.zeros((RATE, 2)), RATE)
    transition_listen.page(tmp_path)
    assert "@@DATA@@" not in (tmp_path / "listen.html").read_text()
    sf.write(tmp_path / "piano.wav", np.zeros((RATE - 1, 2)), RATE)
    with pytest.raises(ValueError, match="Unaligned"):
        transition_listen.media(tmp_path)
