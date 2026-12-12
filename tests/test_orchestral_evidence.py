"""Synthetic checks of the movement boundary. No fitted assets or recordings required."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.orchestral_evidence import trace
from experiments.orchestral_evidence.context import classify_movement, protect, regions
from experiments.orchestral_evidence.listen import combine, verified
from experiments.polyphony import graph
from experiments.polyphony.acoustic import Observations
from experiments.polyphony.fixed import retime_holds
from experiments.polyphony.select import Proposals
from experiments.sections import detect as legacy
from experiments.sections.views import VIEWS
from orchestra.parts import PERC
from symphony.score import Attack, Chair


def test_raw_vote_trace_includes_lost_repeats(monkeypatch):
    def scores(d, _):
        return d["meta"][:, 4], None, None

    monkeypatch.setattr(trace, "scores", scores)
    t = ([0.50, 0.54], [0.51, 0.549], [], [], [])
    blocks = []
    for times in t:
        m = np.zeros((len(times), 12))
        m[:, 0] = times
        m[:, 1] = m[:, 0] + 0.037
        m[:, 2] = 67
        m[:, 4] = [0.95, 0.85][: len(times)]
        blocks.append({"meta": m, "repair": np.zeros(len(m))})
    first = trace.Trace(blocks)
    first.add(blocks, 0, 1, 20, None, joint=True)
    assert len(first.rows) == 1 and len(first.absorbed) == 2
    assert {row[1] for row in first.absorbed} == {0, 1}
    revised = trace.Trace(blocks)
    revised.add(blocks, 0, 1, 21, None)
    assert len(revised.rows) == 2 and not revised.absorbed
    assert sum(v["votes"] for v in revised.coverage()) == 4
    for audit in (first, revised):
        assert not any(v["unaccounted"] or v["multiple_owners"] for v in audit.coverage())


def test_section_audit_names_the_stronger_neighbor():
    m = np.array([[0.50, 0.54, 72], [0.54, 0.7, 72]])
    p = np.zeros((2, 12))
    p[:, 8] = [0.61, 0.85]
    p[:, 0] = [0.21, 0.49]
    p[:, 11] = 0.85
    evidence = legacy.Evidence(m, np.ones(2), np.column_stack([p, np.zeros((2, 9))]), p, p, p, p)
    rows = trace.Trace([])
    rows.rows = [(a, b, []) for a, _, b in m]
    events = legacy.events(evidence, np.ones(70), additional=True)
    report = trace.decisions(rows, evidence, events, joint=True)
    assert report["suppressed"][0][:3] == [0, 8, 1]
    assert report["proposals"][0]["outcomes"][8] == "N"
    assert report["proposals"][0]["outcomes"][0] == "L"
    assert report["proposals"][0]["outcomes"][11] == "R"
    assert sum(report["outcomes"].values()) == 2 * 21
    assert report["outcomes"]["A"] == len(events)
    assert json.dumps(trace.event_records(events, evidence, joint=True), allow_nan=False)


def test_drum_coverage_and_inventory_preservation():
    a = Attack(1.0, 1.4, 67, Chair(8), 77, 0.8, 0.6, 3)
    drum = Attack(1.0, 1.1, 62, Chair(PERC), 65, 0.9, 0.9)
    original = combine([a, replace(a, chair=Chair(0)), replace(a, start=1.03)], [drum])
    hits = np.array(
        [[1.0, 62, 0.9], [1.08, 62, 0.85], [1.0, 48, 0.9], [1.0, 65, 0.5], [3.1, 62, 0.9]]
    )
    report = trace.drum_groups(hits, [v for v in original if v != drum], [drum])
    assert {v["reason"] for v in report} == {
        "selected",
        "timpani route",
        "below threshold",
        "insufficient context",
    }
    offers = Proposals(
        np.array([[1.0, 1.4, 67]]),
        np.ones(1),
        np.ones((1, 21)),
        np.ones((1, 5), bool),
        np.zeros((1, 12)),
        np.zeros((1, 12)),
        False,
        np.array([1.01]),
        np.full((1, 12), 1.81),
    )
    adjusted = retime_holds(original, offers)
    updates, coverage = trace.transfer(original, adjusted, offers)
    assert coverage["retimed"] == {
        "changed": 2,
        "hold ratio": 2,
        "outside model": 1,
        "competing onset": 1,
    }
    assert [r["offer"] for r in updates] == [None, 0, 0, None]
    with pytest.raises(ValueError):
        trace.transfer(original, adjusted[::-1], offers)


def test_neighbor_extension_includes_sparse_future_during_a_long_hold():
    t = np.r_[np.linspace(1.0, 1.5, 100), np.linspace(55.0, 60.0, 80)]
    meta = np.column_stack([t, t + 0.1, np.full(len(t), 69)])
    meta[3, 1] = 57.1
    region, take = next(regions(meta, 2))
    assert len(t[region][take]) == 100
    closest = np.argsort(abs(t - 57.1))[:32]
    assert np.isin(closest, np.arange(len(t))[region]).all()


def test_crowded_chord_keeps_a_continuation_in_each_direction():
    t = np.r_[0.0, np.ones(86), 2.0]
    p = np.full(len(t), 67)
    notes = np.column_stack([t, t + 1.0, p])
    slots = np.zeros((len(t), 16), int)
    weights = np.zeros((len(t), 5, 16))
    weights[:, 2, :] = 0.05
    x = SimpleNamespace(meta=notes)
    model = graph.Input(None, None, None, None, slots, weights)
    protected, added = protect(model, x.meta, np.ones(len(t)))
    assert np.array_equal(protected.affinity[:, :, :16], weights)
    assert (42, 0, 0) in added and (42, len(t) - 1, 1) in added
    assert np.all(protected.affinity[42, :2].sum(axis=1) > 0)


def test_full_graph_and_timing_heads_are_stable_across_seams():
    class Estimate:
        def predict(self, x):
            return 0.01 * np.tanh(x[:, -3])

    rng = np.random.default_rng(116)
    t = np.cumsum(rng.uniform(0.012, 0.14, 380))
    m = np.column_stack([t, t + rng.uniform(0.2, 4, len(t)), rng.integers(43, 83, len(t))])

    def random(*shape):
        return rng.random((len(t), *shape), dtype=np.float32)

    obs = Observations(
        m,
        random(),
        random(21),
        random(5) > 0.5,
        random(12, 95),
        random(61),
        random(208),
        random(12, 12),
        random(128),
        random(12, 16),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(110)
        net = graph.Listener(417, 135).eval()
    heads = (graph.normalize([graph.encode(obs, True)]), [net])
    model = SimpleNamespace(
        detector=heads, acoustic=heads, timing={"start": Estimate(), "hold": Estimate()}
    )
    full, _ = classify_movement(obs, model, False, 300)
    moved, _ = classify_movement(obs, model, False, 4)
    for field in ("scores", "together", "starts", "ends"):
        np.testing.assert_allclose(getattr(full, field), getattr(moved, field), rtol=0, atol=2e-6)


def test_reject_swapped_cache_entries_even_with_the_same_waveform(tmp_path):
    path = tmp_path / "take"
    path.write_bytes(b"synthetic")
    blocks = [{"meta": np.array([[0.1, 0.2, 65 + i]])} for i in range(len(VIEWS))]
    cache = SimpleNamespace(
        path=lambda view, key: path,
        key=lambda view, key: SimpleNamespace(sha256=view.name),
        load=lambda view, key: blocks[VIEWS.index(view)],
    )
    assert len(verified(blocks, path, cache)[1]) == 5
    with pytest.raises(ValueError, match="verified cache"):
        verified(blocks[::-1], path, cache)
    with pytest.raises(ValueError, match="channel slots"):
        verified(blocks[1:], path, cache)
