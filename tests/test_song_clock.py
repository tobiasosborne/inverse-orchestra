"""Small independent checks on the graph, acoustic roles and published time map."""

import json
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.song_clock import analyze, rank
from experiments.song_clock.bars import Edge, edit_prices, landmarks, partition
from experiments.song_clock.clock import build
from experiments.song_clock.evidence import cues
from experiments.song_clock.follow import Path, Policy
from scripts.song_clock_synthetic import synth
from symphony.chamber import write_attacks
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Attack, Chair


def test_bar_marginals_match_exhaustive_paths():
    # Partial measure + three, two + two, or one complete four-beat bar.
    graph = [
        Edge(0, 1, 1, -0.8, partial=True),
        Edge(1, 4, 1, 1.3),
        Edge(0, 2, 0, 0.4),
        Edge(2, 4, 0, 0.5),
        Edge(2, 4, 2, 0.9),
        Edge(0, 4, 2, 0.65),
    ]
    penalty = 0.57
    selected, boundary, best = partition(graph, 4, 3, penalty)
    paths = [[0, 1], [2, 3], [2, 4], [5]]
    scores = []
    for path in paths:
        changes = sum(graph[i].meter != graph[j].meter for i, j in pairwise(path))
        scores.append(sum(graph[i].score for i in path) - penalty * changes)
    prob = np.exp(scores) / np.exp(scores).sum()
    assert [graph.index(item) for item in selected] == paths[np.argmax(scores)]
    assert best == pytest.approx(max(scores))
    for j, item in enumerate(graph):
        assert item.posterior == pytest.approx(sum(p for path, p in zip(paths, prob) if j in path))
    np.testing.assert_allclose(boundary, [1 - prob[0], prob[0], prob[1] + prob[2], 0])


def test_held_solo_and_chord_must_clear_before_a_count_can_be_removed():
    dt = 50
    frames = dt * np.arange(1, 12)
    path = Path(frames, np.full(11, 4), np.arange(11) % 4, 0.0, np.zeros(11, bool), Policy())
    beat = np.full((2, 650), -8.0)
    beat[0, frames] = 7
    beat[0, frames[4]] = -8
    beat[1, frames[5]] = 7
    notes = np.array(
        [[1.0, 5.88, 52, 0], [2.0, 5.90, 65, 1], [6.0, 10.0, 46, 0], [6.0, 10.0, 73, 1]]
    )
    d = {"env": np.ones(650), "beat": beat}

    def cost(e):
        _, support = landmarks(e, path)
        return edit_prices(e, path, support)[0][4]

    measured = cues(d, notes)
    assert np.isfinite(cost(measured))
    assert np.isinf(cost(cues(d, notes, use_solo=False)))
    overlap = notes.copy()
    overlap[0, 1] = 7.1
    assert np.isinf(cost(cues(d, overlap)))
    beat[0, frames[4]] = 7
    assert np.isinf(cost(cues(d, notes)))
    assert np.isfinite(cost(measured))


def test_fractional_pickup_time_and_changed_signature():
    # The first attack precedes the first full pulse by half a pulse.
    e = cues(
        {"env": np.ones(500), "beat": np.zeros((2, 500))},
        np.array([[0.50, 0.95, 60, 1], [1.0, 2.0, 48, 0], [2.0, 3.0, 64, 1], [7.0, 7.9, 69, 1]]),
    )
    path = Path(
        np.arange(1, 8) * 50,
        np.r_[np.full(3, 3), np.full(4, 4)],
        np.r_[np.arange(3), np.arange(4)],
        1.0,
        np.zeros(7, bool),
        Policy(),
    )
    c = build(e, path)
    assert c.pickup == 0.50 and c.meters == ((3, 4), (3, 4), (4, 4))
    np.testing.assert_allclose(c.downbeats, [1, 4])
    a = build(e, path, unit=1.5)
    assert a.pickup == 0.75 and a.meters[-1] == (12, 8)
    np.testing.assert_allclose(a.downbeats, c.downbeats)
    assert np.all(np.diff(c.times) > 0)


def test_anonymous_role_only_and_no_solo_control():
    d = {"beat": np.zeros((2, 600)), "env": np.ones(600)}
    x = [
        Attack(1.0, 2.0, 45, Chair(0), 64, 0.72, 0.4),
        Attack(2.0, 3.0, 58, Chair(12), 72, 0.88, 0.4),
        Attack(3.0, 4.0, 67, Chair(3), 64, 0.76, 0.5),
    ]
    a = cues(d, x)
    b = cues(
        d | {"title": "not an input"},
        [replace(e, chair=Chair(5, 2)) if e.part != 12 else e for e in reversed(x)],
    )
    np.testing.assert_array_equal(a.rows, b.rows)
    np.testing.assert_array_equal(a.harmony, b.harmony)
    assert a.solo.max() > 0.6
    hidden = cues(d, x, use_solo=False)
    assert hidden.solo.max() == 0 and len(hidden.rows) == 2
    with pytest.raises(ValueError):
        rank(d, x, limit=0)
    with pytest.raises(ValueError):
        rank(d, [[0, 1, 42, 0], [1, 1, 51, 1]])


def test_end_to_end_and_exports(tmp_path):
    case = synth("steady", 0, bars=6)
    before = case.attacks.copy()
    readings, controls = analyze(case.d, case.attacks, limit=4)
    assert len(readings) >= 2
    assert len({r.diagnostics["unit"] for r in readings}) >= 2
    choice = readings[0]
    assert choice.score == pytest.approx(sum(choice.diagnostics["terms"].values()))
    assert choice.score >= readings[1].score
    assert all(0 <= r["probability"] <= 1 for r in choice.diagnostics["local"])
    assert len(choice.clock.meters) == len(choice.diagnostics["local"])
    assert np.median(abs(choice.clock.position(case.clock.times) - case.clock.quarters)) < 0.10
    assert len(set(controls["uniform"].meters)) == 1
    assert len(controls["straight"].times) == 2
    np.testing.assert_array_equal(before, case.attacks)
    value = json.loads(json.dumps(choice.as_dict(), allow_nan=False))
    clock = Clock.from_dict(value["clock"])
    events = tuple(
        Attack(float(t), float(end), int(p), Chair(12 if solo else 8), int(vel), float(conf), 1.0)
        for t, end, p, solo, vel, conf in case.attacks
    )
    score, _ = write_attacks(events, clock)
    assert score.attacks == events
    audit_musicxml(score, write_musicxml(score, tmp_path / "clock.musicxml"))
    audit_midi(score, write_midi(score, tmp_path / "clock.mid"))
