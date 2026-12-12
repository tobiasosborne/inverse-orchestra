import numpy as np
import pytest

from experiments.perform import Event, perform, plan, read_midi
from experiments.wind import PARTS
from scripts.night_ferry import midi, notation, validate_midi


def test_new_score_round_trip(tmp_path):
    events, staves = notation()
    assert len(staves) == len(PARTS) == 8
    path = tmp_path / "new.mid"
    midi(events, path)
    validate_midi(path, events)
    played, seconds = read_midi(path)
    assert [(e.part, 2 * e.beat, 2 * e.length, e.pitch, e.velocity) for e in played] == events
    assert len(played) == 517 and seconds == pytest.approx(60 / 102, abs=1e-6)
    with pytest.raises(ValueError):
        validate_midi(path, events[:-1])


def test_common_pulse_and_breath_recovery():
    timing = np.zeros((8, 2))
    score = [
        Event(0, 0, 3, 69, 75),
        Event(0, 3, 1, 69, 75),
        Event(0, 7, 1, 71, 75),
        Event(1, 3, 3, 63, 75),
    ]
    line, _ = plan(score, 0.5, timing, [(0, 1, 0), (1, 1.4, 0)], 88)
    assert line[1]["cue"] == line[3]["cue"] and line[1]["cue"] > 1.5
    assert line[1]["load"] > 0.1 and line[2]["load"] < 0.01
    assert line[0]["duration"] < line[1]["start"] - line[0]["start"]


def test_play_another_pitch_from_only_a_profile():
    shape = np.zeros((1, 19, 46))
    shape[:, :, 0] = 1.0
    bank = {
        "Flute_shapes": shape,
        "Flute_cents": np.zeros(1),
        "Flute_bend": np.zeros(19),
        "Flute_pitches": np.array([76]),
        "Flute_scatter": np.zeros(2),
        "Flute_vibrato": np.array([5, 2]),
        "timing": np.zeros((8, 2)),
    }
    event = Event(0, 0, 1, 79, 80)
    a, report = perform(bank, [event], 0.35, hall=0.6)
    b, _ = perform(bank, [event], 0.35, hall=0.6)
    np.testing.assert_array_equal(a, b)
    assert a.shape[1] == 2 and abs(a).max() == pytest.approx(0.91)
    assert report[0]["outside"] and not report[0]["observed_pitch"]
    assert abs(a[-100:]).max() < 1e-6
