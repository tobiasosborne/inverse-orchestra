"""Synthetic controls for the anonymous chamber clock."""

import numpy as np
import pytest

from experiments.chamber_meter import _complete_opening, alternatives, infer
from experiments.chamber_meter.continuity import repair_pulse_octave
from experiments.chamber_meter.evidence import prepare
from experiments.chamber_meter.pauses import pause_readings
from experiments.chamber_meter.timing import refine_timing
from experiments.conductor import Clock
from experiments.conductor.acoustics import evidence
from experiments.conductor.clock import beat_size
from symphony.score import PPQ, Attack, Chair


def _logits(times, peaks):
    if not len(peaks):
        return np.full_like(times, -9)
    return 16 * np.exp(-((times[:, None] - np.asarray(peaks)) ** 2) / 0.0025).max(axis=1) - 9


def _acoustics(stop, beats, downbeats):
    times = np.arange(int(np.ceil(stop * 50))) / 50
    return {
        "beat": np.stack((_logits(times, beats), _logits(times, downbeats))),
        "env": np.where((times > 0.8) & (times < stop - 0.15), 1.0, 0.0),
    }


def _material(meter):
    width = 4 * meter[0] / meter[1]
    pulse = beat_size(meter)
    start, quarter = 0.91, 0.49
    end = 9 * width
    times = lambda q: start + q * quarter
    audio = _acoustics(
        times(end) + 0.3, times(np.arange(0, end, pulse)), times(np.arange(0, end, width))
    )
    notes = []
    for bar in np.arange(0, end, width):
        for step in np.arange(0, width, 0.5):
            at = bar + step
            notes.append((times(at), times(at + 0.35), 57 + int(at * 2) % 13))
        for step in np.arange(0, width, pulse):
            at = bar + step
            notes.append((times(at), times(at + 0.6), 42 + int(bar) % 5))
    return audio, np.array(sorted(notes)), start


@pytest.mark.parametrize("meter", [(2, 4), (3, 4), (4, 4), (5, 4), (6, 8), (9, 8)])
def test_exact_written_grid_for_distinct_acoustic_pulses(meter):
    audio, notes, first = _material(meter)
    reading = infer(audio, notes)
    assert reading.meters[0] == meter
    assert len(reading.meters) == 9
    assert reading.pickup == 0
    assert reading.times[0] == pytest.approx(first, abs=0.08)
    assert np.allclose(reading.bars * PPQ, np.rint(reading.bars * PPQ), atol=1e-8, rtol=0)
    assert np.all(np.diff(reading.times) > 0)


def test_no_dependence_on_pitch_event_order_or_identity_fields():
    d, notes, _ = _material((3, 4))
    original = infer(d, notes).as_dict()
    reversed_attacks = [
        Attack(a, b, int(p), Chair(i % 5), 64, 0.5, 0.5) for i, (a, b, p) in enumerate(notes[::-1])
    ]
    assert infer(d | {"title": "metadata ignored"}, reversed_attacks).as_dict() == original
    assert alternatives(d, notes, limit=3)[0].as_dict() == original


def test_detect_repeated_cue_without_dropping_the_music():
    d = _acoustics(10.0, [5.0, 5.5, 6.0, 6.5], [5.0, 6.5])
    count_in = [(t, t + 0.26, 91) for t in (1.0, 1.6, 2.2, 2.8, 3.4)]
    ensemble = [(5.0, 6.0, 60), (5.01, 6.0, 67), (5.5, 5.9, 61), (6.0, 7.0, 62)]
    notes = np.array(count_in + ensemble)
    ac, used, trimmed = prepare(d, notes)
    assert trimmed == len(count_in)
    np.testing.assert_equal(used[:, :3], ensemble)
    assert not ac["env"][:230].any()
    assert d["env"][60] > 0
    carried = np.array(count_in + [(4.0, 5.3, 91)] + ensemble)
    assert prepare(d, carried)[2] == 0


def test_full_bar_opening_preserves_audible_phase():
    meter = ((3, 4),) * 3
    q = np.arange(8, dtype=float)
    bars = np.array([0, 1, 4, 7], dtype=float)
    clock = Clock(2.0 + 0.5 * q, q, bars, meter, pickup=1.0)
    new = _complete_opening(clock)
    assert new is not None
    assert new.pickup == 0.0
    np.testing.assert_allclose(new.bars, [0, 3, 6, 9])
    np.testing.assert_allclose(new.time(q + 2), clock.time(q))
    pickup = Clock(0.05 + 0.5 * q, q, bars, meter, pickup=1.0)
    assert _complete_opening(pickup) is None


def test_treat_sustained_octave_flip_as_missing_quarters():
    times = np.r_[np.arange(9) / 2, np.arange(5.0, 15.0)]
    q = np.arange(len(times), dtype=float)
    bars = np.arange(0, 19, 3, dtype=float)
    clock = Clock(times, q, bars, ((3, 4),) * 6)
    real_beats = np.arange(0, 14.0, 0.5)
    notes = np.column_stack(
        (real_beats, real_beats + 0.24, np.full(len(real_beats), 64), np.zeros(len(real_beats)))
    )
    d = _acoustics(15.0, times, times[::3])
    new = repair_pulse_octave(clock, evidence(d, notes))
    assert new is not None
    assert new.time(9) == pytest.approx(4.5, abs=0.06)
    assert new.position(9.0) == pytest.approx(18, abs=0.09)
    sparse = notes[np.isin(real_beats, times)]
    assert repair_pulse_octave(clock, evidence(d, sparse)) is None


def test_hold_removal_retains_regular_and_odd_meter_options():
    q = np.arange(31, dtype=float)
    times = 0.6 * q
    bars = np.arange(0, 31, 3, dtype=float)
    clock = Clock(times, q, bars, ((3, 4),) * 10)
    kept = np.r_[q[:11], q[14:]]
    heard = [(k * 0.6, k * 0.6 + (1.45 if k == 10 else 0.25), 63, 0) for k in kept]
    heard.extend((9.0, 9.55, p, 0) for p in (59, 67))
    notes = np.array(sorted(heard))
    quiet = _acoustics(19.0, 0.6 * kept, 0.6 * bars[bars != 12])
    readings = pause_readings(clock, evidence(quiet, notes))
    assert len(readings) == 3
    assert {m for c in readings for m in set(c.meters)} == {(3, 4), (5, 8), (7, 8)}
    regular = readings[0]
    assert len(regular.meters) == 9
    assert regular.position(9.0) == pytest.approx(12.0)
    assert regular.position(6.0) == pytest.approx(10.0)
    marked = _acoustics(19.0, times, 0.6 * bars)
    assert pause_readings(clock, evidence(marked, notes)) == []


def test_local_onset_refinement_never_changes_bars_or_pulse_count():
    q = np.arange(25, dtype=float)
    grid = 0.47 * q + 0.65
    error = 0.036 * np.sin(0.51 * q) + 0.012
    bars = q[::3]
    clock = Clock(grid + error, q, bars, ((3, 4),) * 8)
    onset = 0.47 * np.arange(0, 24.0, 0.5) + 0.65
    notes = np.column_stack((onset, onset + 0.16, np.full(len(onset), 64), np.zeros(len(onset))))
    refined = refine_timing(clock, notes)
    assert refined is not None
    assert np.array_equal(refined.bars, clock.bars)
    assert np.array_equal(refined.quarters, clock.quarters)
    assert np.mean(abs(refined.times - grid)) < np.mean(abs(clock.times - grid))
    assert np.max(abs(refined.times - clock.times)) <= 0.045 + 1e-9
