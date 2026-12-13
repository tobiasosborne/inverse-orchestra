"""Path counting, independent optimality checks and intact controls."""

import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.time_repair import repair
from experiments.time_repair.lattice import STEPS, solve
from scripts.time_repair_synthetic import CLEAN, RATIOS, synth
from symphony.chamber import write_attacks
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Attack, Chair


def test_dynamic_program_and_forced_identity_margin_match_enumeration():
    rng = np.random.default_rng(38)
    n = 5
    width = 3
    x = rng.normal(size=(n, len(STEPS), width))
    x[:, 1:] *= 2.3
    start = np.array([0.0, -1.0, -2.0])
    terminal = np.array([0.0, -0.5, -0.4])
    path = solve(np.array([0.50, 0.52, 0.71, 0.72, 0.72]), x, start, terminal)
    routes = []

    def visit(i, k, p, cost, mask):
        if i == n:
            routes.append((cost + terminal[p], mask))
            return
        for j, (step, count) in enumerate(STEPS):
            if i + step > n:
                continue
            used = set(range(i, i + step)) if j else set()
            visit(
                i + step,
                j,
                (p + count) % width,
                cost + x[i, j, p] + path.trans[i, k, j],
                mask | used,
            )

    for p in range(width):
        visit(0, 0, p, start[p], set())
    best = max(v for v, _ in routes)
    assert path.best == pytest.approx(best)
    assert max(start + path.backward[0, 0]) == pytest.approx(best)
    for a, b in [(0, n), (2, 3), (1, 4), (0, 1), (4, 5)]:
        fixed = max(v for v, used in routes if used.isdisjoint(range(a, b)))
        assert path.margin(a, b) == pytest.approx(best - fixed)


@pytest.mark.parametrize("kind", CLEAN)
def test_intact_performance_is_not_made_metronomic(kind):
    x = synth(kind, 7)
    before = x.events.copy()
    result, report = repair(x.seed, x.events, x.d)
    assert result is x.seed
    assert not report["changed"]
    np.testing.assert_array_equal(x.events, before)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "kind", (*RATIOS, "pulse_extra", "pulse_skip", "both", "cancel", "outage", "conflict")
)
def test_local_faults_restore_absolute_positions_without_moving_attacks(kind):
    x = synth(kind, 0)
    before = x.events.copy()
    result, report = repair(x.seed, x.events, x.d)
    assert report["changed"]
    assert np.max(abs(result.position(x.good.times) - x.good.quarters)) < 0.125
    assert report["sections"][0]["edits"][0]["margin"] >= 0
    np.testing.assert_array_equal(x.events, before)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("kind", ("extra", "skip"))
def test_silent_hold_does_not_move_the_following_phrase(kind):
    x = synth(kind, 0)
    result, report = repair(x.seed, x.events, x.d)
    assert report["changed"] and report["review"]
    after = x.good.times[x.stop :]
    assert np.max(abs(result.position(after) - x.good.position(after))) < 0.125


@pytest.mark.parametrize("kind", ("audible", "phase"))
def test_pickup_before_first_downbeat(kind):
    x = synth(kind, 0)
    result, report = repair(x.seed, x.events, x.d)
    assert report["changed"]
    assert result.pickup == x.good.pickup
    assert len(result.meters) == len(x.good.meters)
    np.testing.assert_allclose(result.downbeats, x.good.downbeats, atol=0.07)


def test_declared_meter_boundary_stays_at_the_same_instant():
    x = synth("meter", 0)
    # A count error occupies exactly two bars of the first stable span.
    good = x.good
    bars = np.r_[np.arange(0, good.bars[x.start // 4] + 9, 4), good.bars[x.start // 4 + 1 :] + 8]
    warped = good.quarters + np.clip(good.quarters - 8, 0, 8)
    seed = Clock(good.times, warped, bars, ((4, 4),) * 2 + good.meters)
    result, report = repair(seed, x.events, x.d)
    assert len(report["sections"]) == 2 and report["changed"]
    changes = np.flatnonzero([a != b for a, b in zip(result.meters, result.meters[1:])])
    assert len(changes) == 1
    assert result.time(result.bars[changes[0] + 1]) == pytest.approx(good.times[x.start])
    assert np.max(abs(result.position(good.times) - good.quarters)) < 0.125


def test_clocks_retain_acoustic_identity_through_exports(tmp_path):
    x = synth("slow", 0)
    attacks = tuple(
        Attack(float(a), float(b), int(p), Chair(0, int(j) + 1), 68, 1.0, 1.0)
        for a, b, p, j in x.events
    )
    original = x.seed.as_dict()
    result, report = repair(x.seed, attacks, x.d)
    assert x.seed.as_dict() == original
    assert report["attacks"] == len(attacks)
    assert (
        result.as_dict()
        == repair(replace(x.seed, source="other", score=100), attacks, x.d)[0].as_dict()
    )
    score, _ = write_attacks(attacks, result)
    assert score.attacks == attacks
    audit_musicxml(score, write_musicxml(score, tmp_path / "events.musicxml"))
    audit_midi(score, write_midi(score, tmp_path / "events.mid"))


def test_no_events_abstains():
    x = synth("steady", 0)
    result, report = repair(x.seed, [], x.d)
    assert result is x.seed and report["review"]
