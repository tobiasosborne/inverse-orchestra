import numpy as np
from scipy.signal import fftconvolve

from experiments.layers import PITCHES, RATE, Room, propose, review
from experiments.oboe import H, fit, norm


def test_response_recovery():
    rng = np.random.default_rng(42)
    pulse = rng.normal(size=RATE * 2)
    pulse[RATE:] = 0
    h = np.zeros(300)
    h[[0, 165, 242]] = [1, 0.6, -0.3]
    channel = Room.estimate(pulse, fftconvolve(pulse, h)[: len(pulse)])
    source = rng.normal(size=RATE)
    source[-1000:] = 0
    recorded = fftconvolve(source, h)[: len(source)]
    assert np.linalg.norm(channel.compensate(recorded) - source) < 0.5 * np.linalg.norm(
        source - recorded
    )


def test_one_renderer_cannot_overturn_a_note():
    votes = np.zeros((7, len(PITCHES)))
    votes[:, [0, 12]] = [1, 0.9]
    room = votes[:, ::-1]
    result, audit = review(votes, votes, votes, room, votes, np.ones(7, bool))
    assert np.all(result == 0)
    assert all("dry_support" in row["vetoes"] for row in audit)


def test_correct_an_octave_only_with_stable_periodic_evidence():
    detector = np.zeros((8, len(PITCHES)))
    detector[:, [0, 12]] = [0.88, 1]
    synth = detector.copy()
    synth[:, 0] = 1.4
    period = detector.copy()
    period[:, [0, 12]] = [0.95, 0.90]
    period[2, 0] = 0.1
    active = np.ones(8, bool)
    active[-1] = False
    fixed, audit = review(detector, synth, synth, synth, period, active)
    assert fixed.tolist() == [0, 0, 12, 0, 0, 0, 0, 12]
    assert audit[2]["vetoes"] == ["periodic"]
    np.testing.assert_array_equal(detector.argmax(1), 12)


def test_late_attack_silence_and_spike():
    shape = norm(np.array([1 / H**1.5]))
    model = fit([69], [0], shape)
    x = np.zeros(RATE)
    x[1000] = 0.8
    tone = model.play(69, 0, 0.4)
    start = round(0.3 * RATE)
    x[start : start + len(tone)] = tone
    result = propose(x, model, model, {"dry": None})["dry"]
    for events in result["notes"].values():
        assert len(events) == 1
        a, b, p = events[0]
        assert p == 69 and abs(a - 0.3) < 0.03 and abs(b - 0.7) < 0.05
    silence = propose(x * 0, model, model, {"dry": None})["dry"]
    assert not any(silence["notes"].values())
