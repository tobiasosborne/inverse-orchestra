from collections import Counter

import numpy as np
import pytest

from experiments.duet.write import count_events, ledger, playback, write
from experiments.metre.score import _cadences, arrange, interpret
from scripts.duet_written import written
from scripts.metre_study import select


def example(count, pickup=0, step=30, split=1):
    frames = 8 + np.arange(36 + pickup) * step
    z = np.full((2, frames[-1] + step), -8.0)
    z[0, frames] = 6
    z[1, frames[pickup::count]] = 6
    notes = []
    for i, t in enumerate(frames / 50):
        bass = 36 if (i - pickup) % count == 0 else 55
        notes.append((t, t + 0.3, bass, 0))
        for j in range(split):
            a = t + j * step / (50 * split)
            notes.append((a, a + 0.1, 65 + j, 1))
    return z, np.array(notes)


@pytest.mark.parametrize(
    ("count", "pickup", "step", "split", "meter"),
    [(3, 1, 30, 1, (3, 4)), (4, 0, 40, 2, (4, 4)), (4, 0, 32, 3, (6, 8))],
)
def test_infer_and_export(tmp_path, count, pickup, step, split, meter):
    beat, events = example(count, pickup, step, split)
    draft = arrange({"beat": beat}, events)
    assert draft.reading.meter == meter
    assert draft.pickup == pickup * 12
    assert len(ledger(draft)) == len(events)
    xml = tmp_path / "score.musicxml"
    write(draft, xml)
    assert count_events(xml) == Counter(ledger(draft))
    playback(draft, tmp_path / "play.mid")
    assert written(xml, xml)["written"]["f1"] == 1


def test_strong_secondary_accent_and_anonymous_input():
    beat, events = example(4, 1, 40)
    beat[1, 8 + np.arange(3, 37, 4) * 40] = 5
    a = arrange({"beat": beat, "id": "irrelevant"}, events)
    b = arrange({"beat": beat, "room": "ignored"}, events[::-1])
    assert a.reading.meter == (4, 4)
    assert a.pickup == 12
    np.testing.assert_array_equal(a.bars, b.bars)
    np.testing.assert_array_equal(a.reading.beats, b.reading.beats)
    assert Counter(ledger(a)) == Counter(ledger(b))


def test_long_pickup_is_not_an_empty_opening_bar():
    beat, events = example(3, 0, 25)
    t = 0.16 + np.arange(36) / 2
    beat[1, 8] = -8
    isolated = events[(events[:, 0] == t[0]) | (events[:, 0] >= t[3])]
    reading = interpret(beat, isolated, t, 3, 0)
    assert reading.phase == 1
    assert reading.down[0] == t[3]


def test_accelerating_pickup_requires_a_break_in_the_accompaniment():
    pulses = np.arange(10) / 2
    piano = [(t, t + 0.3, p, 0) for t in (0, 3.0) for p in (36, 48)]
    solo = [(t, t + 0.1, 72, 1) for t in (0.4, 1.0, 1.55, 2.0, 2.25, 2.5, 2.75)]
    stretched = _cadences(pulses, 3, 0, np.array(sorted(piano + solo)))
    np.testing.assert_allclose(stretched[:4], [0, 1.55, 2.275, 3.0])
    piano.append((1.5, 1.75, 43, 0))
    original = _cadences(pulses, 3, 0, np.array(sorted(piano + solo)))
    np.testing.assert_array_equal(original, pulses)


def test_select_excludes_the_whole_held_out_performance():
    scores = {
        "first": {"fixed": 0.7, "smooth": 0.6, "flexible": 0.55},
        "second": {"fixed": 0.1, "smooth": 0.9, "flexible": 0.25},
    }
    assert select(scores, "second") == "fixed"
    assert select(scores) == "smooth"
    with pytest.raises(ValueError):
        select({"first": scores["first"]}, "first")


@pytest.mark.parametrize(("count", "step"), [(3, 16), (4, 54)])
def test_missing_alternate_pulses_under_rubato(count, step):
    intervals = np.rint(step * (1 + 0.07 * np.cos(np.arange(12 * count) / 5))).astype(int)
    frames = 10 + np.r_[0, np.cumsum(intervals)]
    beat = np.full((2, frames[-1] + step), -8.0)
    beat[0, frames] = 6.0
    beat[0, frames[: len(frames) // 3 : 2]] = -7.0
    beat[1, frames[1::count]] = 6.0
    events = []
    for i, t in enumerate(frames / 50):
        events.append((t, t + 0.29, 44 if i % count == 1 else 58, 0))
        events.append((t, t + 0.23, 72 + i % 8, 1))
    draft = arrange({"beat": beat}, np.array(events))
    assert draft.reading.meter == (count, 4)
    assert draft.pickup == 12
    np.testing.assert_allclose(draft.reading.beats, frames / 50, atol=0.021)
