"""Small independent scores for elapsed origin, written scale and detector controls."""

import json
from dataclasses import replace

import numpy as np
import pytest

from experiments.conductor import Clock
from experiments.entrance import analyze, rank, transform
from scripts.beethoven_grade import read_musicxml
from symphony.chamber import write_attacks
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Attack, Chair


def regular(meter=(4, 4), bars=12, tempo=0.4, begin=0.8):
    width = 4 * meter[0] / meter[1]
    quarters = np.arange(0, bars * width + 0.01, 0.5)
    times = begin + quarters * tempo
    clock = Clock(times, quarters, np.arange(bars + 1) * width, (meter,) * bars)
    frames = round(50 * times[-1]) + 2
    beat = np.full((2, frames), -6.0)
    for line, t in enumerate((clock.beats, clock.downbeats)):
        beat[line, np.rint(t * 50).astype(int)] = 6.0
    return clock, {"env": np.ones(frames), "beat": beat}


def attacks(clock, positions, *, duration=0.12):
    on = clock.time(positions)
    return np.column_stack((on, on + duration, 60 + np.arange(len(on)) % 7))


def test_coarse_and_fine_pulses_get_different_units():
    seed, d = regular()
    on_beats = attacks(seed, np.arange(48))
    on_subdivisions = attacks(seed, np.arange(0, 48, 0.25), duration=0.08)
    original = on_beats.copy()
    coarse = rank(d, on_beats, seed=seed, limit=1)[0]
    fine = rank(d, on_subdivisions, seed=seed, limit=1)[0]
    assert coarse.scale == 0.5 and coarse.clock.meters[0] == (2, 4)
    assert fine.scale == 1.0 and fine.clock.meters[0] == (4, 4)
    np.testing.assert_array_equal(coarse.clock.downbeats, seed.downbeats)
    np.testing.assert_array_equal(coarse.clock.position(on_beats[:, 0]), np.arange(48) * 0.5)
    np.testing.assert_array_equal(on_beats, original)


def test_dotted_pulse_becomes_simple_beat_with_triplets():
    seed, d = regular((6, 8), tempo=0.65)
    full = attacks(seed, np.arange(0, 36, 0.5))
    sparse = attacks(seed, np.arange(0, 36, 1.5))
    compressed = rank(d, full, seed=seed)[0]
    assert compressed.scale == 2 / 3 and compressed.clock.meters[0] == (2, 4)
    np.testing.assert_allclose(compressed.clock.beats, seed.beats)
    np.testing.assert_allclose(compressed.clock.position(full[:, 0]), np.arange(72) / 3)
    assert rank(d, sparse, seed=seed)[0].scale == 1


def test_a_full_bar_and_a_pickup_keep_nominal_position_but_not_elapsed_time(tmp_path):
    seed, d = regular()
    x = attacks(seed, np.arange(3, 47, 0.5))
    heard = tuple(Attack(float(t), float(end), int(p), Chair(0), 64, 1.0, 1.0) for t, end, p in x)
    choices = rank(d, heard, seed=seed)
    assert choices[0].origin == 0
    partial = next(r.clock for r in choices if r.origin == 3 and r.scale == 1)
    assert partial.pickup == 1
    np.testing.assert_allclose(partial.downbeats, seed.downbeats[1:])
    for name, c, expected in [("full", seed, 3), ("fragment", partial, 0)]:
        score, _ = write_attacks(heard, c)
        assert score.attacks == heard
        xml = write_musicxml(score, tmp_path / f"{name}.musicxml")
        audit_musicxml(score, xml)
        audit_midi(score, write_midi(score, tmp_path / f"{name}.mid"))
        reread = read_musicxml(
            xml, {v.code: (v.section, v.desk) for v in score.chairs}, concert_pitch=True
        )
        first = min(reread.notes, key=lambda n: n.elapsed)
        assert first.position == 3 and first.elapsed == expected


def test_repeated_pitch_sets_disambiguate_a_compressed_opening():
    seed, d = regular(bars=14)
    motif = np.array([60, 64, 67, 65, 68, 71, 69, 67, 63, 59])
    x = attacks(seed, np.r_[np.arange(10) * 0.9, 24 + np.arange(10)])
    x[:, 2] = np.tile(motif, 2)
    result, diagnostics, head = analyze(d, x, seed=seed)
    assert head.trim == 0 and head.echoed == -0.5 and head.similarity > 0.9
    assert diagnostics["head"]["join"] > 0 and result[0].origin == -0.5
    revised = result[0].clock
    assert np.all(np.diff(revised.times) > 0)
    assert revised.position(x[0, 0]) == pytest.approx(0)
    # After the opening, only the origin and written scale change.
    np.testing.assert_allclose(
        revised.position(x[-5:, 0]), result[0].scale * (seed.position(x[-5:, 0]) + 0.5)
    )
    shuffled = x.copy()
    shuffled[10:, 2] = motif[::-1]
    assert analyze(d, shuffled, seed=seed)[2].echoed == 0


def test_low_level_boundary_note_can_be_rejected_for_origin_only():
    seed, d = regular(begin=0.03)
    x = attacks(seed, [0, 1.5, 2, 2.5, 3])
    x[0, 1] = x[1, 0] + 0.1
    d["env"][:20] = 0.001
    result, _, head = analyze(d, x, seed=seed)
    assert head.rejected == 1 and result[0].origin == 1.5
    assert result[0].clock.position(x[1, 0]) == pytest.approx(0)
    assert len(x) == 5


def test_anonymous_ranking_and_transparent_alternatives():
    seed, d = regular()
    x = attacks(seed, np.arange(48))
    modified = np.column_stack([x[::-1], np.arange(len(x))])
    other = rank(
        d | {"work": "ignored", "nominal_meter": (3, 8)},
        modified,
        seed=replace(seed, source="other", score=1000),
    )
    baseline = rank(d, x, seed=seed)
    for a, b in zip(baseline, other, strict=True):
        assert (a.scale, a.origin, a.score) == (b.scale, b.origin, b.score)
        np.testing.assert_array_equal(a.clock.times, b.clock.times)
        json.dumps(a.as_dict(), allow_nan=False)
    assert len({(a.scale, a.origin) for a in baseline}) == len(baseline)


def test_retains_meter_change_times_and_rejects_bad_inputs():
    q = np.arange(15.0)
    c = Clock(q * 0.45, q, np.array([0.0, 3.0, 6.0, 10.0, 14.0]), ((3, 4),) * 2 + ((4, 4),) * 2)
    compressed = transform(c, 0.5)
    assert compressed.meters == ((3, 8),) * 2 + ((2, 4),) * 2
    np.testing.assert_array_equal(c.downbeats, compressed.downbeats)
    with pytest.raises(ValueError):
        transform(c, 2 / 3)
    with pytest.raises(ValueError):
        transform(c, 0.5, 14)
    with pytest.raises(ValueError):
        rank({}, [], seed=c, limit=0)
    with pytest.raises(ValueError):
        rank({}, [[0, 0, 60]], seed=c)
