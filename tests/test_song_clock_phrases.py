"""Independent controls for same-take timing evidence and recurrence losses."""

import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.song_clock.evidence import cues
from experiments.song_clock.phrases import CONTROLS, analyze, division
from experiments.song_clock.phrases.chain import constraint, solve
from experiments.song_clock.phrases.links import Option
from experiments.song_clock.phrases.meter import prevailing, strength
from experiments.song_clock.phrases.recurrence import Return, _screen, accent_transfer, melody
from scripts.song_clock_evaluate import evaluate
from scripts.song_clock_phrase_synthetic import performance
from symphony.chamber import write_attacks
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Attack, Chair


def alternative(j, n, score, rate):
    return Option(n, np.linspace(j * 120, (j + 1) * 120, n + 1), score, rate, rate, {})


@pytest.mark.parametrize("fractional", [False, True])
def test_counts_with_recurrence_match_exhaustive_search(fractional):
    rows = [
        [alternative(0, 3, 7, 0.08), alternative(0, 4, 0, 0.2)],
        [alternative(1, 2, 2, 0.1), alternative(1, 3, 0, -0.2)],
        [alternative(2, 3, 2, 0.1), alternative(2, 4, 3, 0.04)],
        [alternative(3, 2, 4, 0.02), alternative(3, 3, 0, -0.03)],
    ]
    ends = (19.0, 222.0, 259.0, 462.0) if fractional else ()
    pair = Return(0, 2, 2, 4, 0.9, 0.8, "melody" if ends else "harmony", ends)
    local = solve(rows)
    assert tuple(local.index) == (0, 0, 1, 0)

    def cost(path):
        spans = [row[k] for row, k in zip(rows, path, strict=True)]
        value = sum(v.score for v in spans)
        value -= 6.0 * np.sum(np.diff([v.left for v in spans]) ** 2)
        frames = np.concatenate([spans[0].frames, *[v.frames[1:] for v in spans[1:]]])
        at = ends or [0.0, 240.0, 240.0, 480.0]
        error = np.interp(at, frames, np.arange(len(frames))) @ [-1, 1, 1, -1]
        assert constraint(rows, pair, 5.0).residual(path) == pytest.approx(error)
        return value - 5.0 * pair.weight * max(0.0, abs(error) - (0.22 if ends else 0.0))

    scores = {idx: cost(idx) for idx in product([0, 1], repeat=4)}
    joint = solve(rows, [pair], 5.0)
    assert joint.solver == "integer program"
    assert tuple(joint.index) == max(scores, key=scores.get) == (0, 0, 0, 0)
    assert joint.utility == pytest.approx(max(scores.values()))
    for j, margin in enumerate(joint.margin):
        rival = joint.index.copy()
        rival[j] = 1 - rival[j]
        assert margin == pytest.approx(joint.utility - scores[tuple(rival)])
    # With weak recurrence evidence, independent timing may override agreement.
    np.testing.assert_array_equal(solve(rows, [pair], 0.05).index, local.index)


def test_same_sung_notes_do_not_force_the_same_number_of_beats():
    a = SimpleNamespace(frames=np.array([0, 150, 300, 600]), raw=np.arange(0, 601, 50))
    pair = Return(0, 1, 2, 3, 0.99, 1.0)
    # Same three attacks at a slower tempo, versus a melody sung in
    # augmentation above six attacks that preserve the initial tempo.
    assert _screen(a, pair, np.array([0, 50, 100, 300, 400, 500]))
    assert not _screen(a, pair, np.array([0, 50, 100, 300, 350, 400, 450, 500, 550]))
    # No transfer of accents across unmatched spans.
    x = np.arange(len(a.raw), dtype=float)
    y = accent_transfer(x, np.array([3, 3, 6]), [pair], a.raw)
    np.testing.assert_array_equal(x, y)
    y = accent_transfer(x, np.array([3, 6, 3]), [pair], a.raw)
    assert 0 < y[0] < y[9] < 9
    np.testing.assert_array_equal(x[4:9], y[4:9])


def test_transposed_contour_and_noninteger_endpoints():
    offsets = np.array([0, 0.5, 1.5, 2.0, 3.0, 3.5, 4.5])
    pitches = np.array([60, 62, 66, 65, 57, 59, 62])
    start = np.r_[1.25 + offsets, 8.5 + offsets * 1.1]
    notes = np.column_stack([start, start + 0.32, np.r_[pitches, pitches + 5], np.ones(14)])
    a = SimpleNamespace(frames=np.arange(50, 801, 100))
    e = cues({"env": np.ones(900), "beat": np.zeros((2, 900))}, notes)
    pairs = melody(e, a)
    assert pairs and pairs[0].similarity == pytest.approx(1.0)
    assert pairs[0].endpoints == pytest.approx(tuple(50 * start[[0, 6, 7, 13]]))
    notes[:, 2] = 60
    assert not melody(cues({"env": np.ones(900), "beat": np.zeros((2, 900))}, notes), a)


def test_division_and_prevalent_accents_are_separate():
    heavy = np.tile([3.0, 0.0, 2.8, 0.0], 12)
    assert prevailing(heavy) == 4
    assert strength(heavy, 4).mean() > 0.8
    assert prevailing(np.tile([2.0, 0.0, 0.0], 15)) == 3
    frames = np.arange(0, 651, 50)

    def unit(beat):
        starts = np.ravel(np.arange(13)[:, None] + beat)
        rows = np.column_stack(
            [starts, starts + 0.1, np.full(len(starts), 58), np.zeros(len(starts))]
        )
        return division(SimpleNamespace(rows=rows), frames)[0]

    assert unit([0.0, 0.5]) == 1.0
    assert unit([0.0, 1 / 3, 2 / 3]) == 1.5
    assert unit([0.0, 1 / 3, 1 / 2, 2 / 3]) == 1.0


def test_changed_count_timing_and_exports(tmp_path):
    case = performance("return_hold", 3)
    before = case.attacks.copy()
    reading, controls = analyze(case.d, case.attacks)
    assert tuple(controls) == CONTROLS
    assert reading.diagnostics["solver"] == "integer program"
    assert any(v["count"] != v["independent"] for v in reading.diagnostics["intervals"])
    assert evaluate(reading.clock, case)["pulse_position"] > 0.95
    assert evaluate(controls["no_recurrence"], case)["pulse_position"] < 0.65
    assert len(set(controls["uniform"].meters)) == 1
    assert all(0 <= v["edge_mass"] <= 1 for v in reading.diagnostics["bar_edges"])
    np.testing.assert_array_equal(case.attacks, before)
    payload = json.loads(json.dumps(reading.as_dict(), allow_nan=False))
    clock = Clock.from_dict(payload["clock"])
    events = tuple(
        Attack(float(t), float(end), int(p), Chair(12 if solo else 8), int(vel), float(conf), 1.0)
        for t, end, p, solo, vel, conf in case.attacks
    )
    score, _ = write_attacks(events, clock)
    assert score.attacks == events
    audit_musicxml(score, write_musicxml(score, tmp_path / "clock.musicxml"))
    audit_midi(score, write_midi(score, tmp_path / "clock.mid"))
