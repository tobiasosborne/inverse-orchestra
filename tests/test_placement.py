from dataclasses import replace

import numpy as np
import pytest

from experiments.conductor import Clock
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.placement import ordered, place
from symphony.score import Attack, Chair


def note(t, desk=1, strength=0.9):
    return Attack(t, t + 0.078, 64, Chair(9, desk), 68, strength, 0.85)


def clock():
    return Clock(np.array([0.0, 4.0]), np.array([0.0, 4.0]), np.array([0.0, 4.0]), ((4, 4),))


def test_close_repetitions_do_not_disappear_in_the_score(tmp_path):
    attacks = [note(0.55), note(0.5), note(1.0), note(0.5, 2)]
    score, report = place(attacks, clock())
    assert len(score.notes) == 4 and tuple(attacks) == score.attacks
    assert report["unwritten"] == []
    tick = {n.attack: n.start for n in score.notes}
    assert tick[1] < tick[0] < tick[2] and tick[1] == tick[3]
    assert set(report["relocated"][0]) == {"from", "to", "attack"}
    xml = write_musicxml(score, tmp_path / "concert.musicxml")
    assert audit_musicxml(score, xml)["attacks"] == 4
    midi = write_midi(score, tmp_path / "score.mid")
    audit_midi(score, midi)


def test_too_late_and_unresolvable_unison_are_counted():
    attacks = [note(0.25), note(0.25, strength=0.4), note(4.4)]
    score, report = place(attacks, clock())
    assert [n.attack for n in score.notes] == [0]
    assert report["unwritten"] == [
        {"attack": 1, "reason": "same_key_conflict"},
        {"attack": 2, "reason": "out_of_range"},
    ]
    assert len(score.attacks) == 3
    with pytest.raises(ValueError, match="No onset"):
        place([note(4.4)], clock())


def test_ordered_matching_releases_the_middle_slot_when_needed():
    events = [note(0.25), note(0.30), note(0.49), note(2.4)]
    slot = np.arange(4)
    t = np.array([0.0, 0.25, 0.5, 2.4])
    initial = np.array([1, 1, 2, 3])
    actual, miss = ordered(events, slot, t, initial, 0.25)
    assert np.array_equal(actual, slot) and not miss
    events[1] = replace(events[1], confidence=0.2)
    actual, miss = ordered(events, slot, t, initial, 0.06)
    assert actual.tolist() == [1, -1, 2, 3] and miss == {1: "same_key_conflict"}


def test_sustained_run_can_outgrow_the_original_subdivision(tmp_path):
    attacks = [note(i / 12) for i in range(12)]
    score, report = place(attacks, clock(), tolerance=0.052)
    assert len(score.notes) == 12 and not report["unwritten"]
    assert report["maximum_seconds"] < 0.052
    assert audit_musicxml(score, write_musicxml(score, tmp_path / "fast.musicxml"))["attacks"] == 12


def test_release_orders_an_ornament_without_arpeggiating_a_real_chord():
    grace = replace(note(0.45), pitch=62, end=0.49)
    main = note(0.5)
    score, record = place((main, grace), clock(), separate_releases=True)
    assert record["same_desk_groups"][0]["decision"] == "separated"
    assert score.notes[0].attack == 1 and score.notes[0].start < score.notes[1].start
    chord, record = place((main, replace(grace, end=0.8)), clock(), separate_releases=True)
    assert record["same_desk_groups"][0]["decision"] == "overlap"
    assert chord.notes[0].start == chord.notes[1].start


def test_ordered_assignment_matches_exhaustive_search():
    from itertools import combinations

    rng = np.random.default_rng(42)
    slots = np.arange(5)
    time = slots * 0.12
    initial = np.zeros(5, int)
    for _ in range(20):
        attacks = [
            note(a, strength=rng.uniform(0.25, 0.95)) for a in sorted(rng.uniform(0.12, 0.48, 5))
        ]
        best = None
        for size in range(6):
            for ids in combinations(range(5), size):
                for pos in combinations(range(5), size):
                    diff = [abs(time[j] - attacks[i].start) for i, j in zip(ids, pos, strict=True)]
                    if max(diff, default=0) > 0.13:
                        continue
                    merit = (
                        size,
                        sum(attacks[i].confidence for i in ids),
                        -sum(diff) - 0.32 * 0.13 * sum(j != 0 for j in pos),
                    )
                    if best is None or merit > best:
                        best = merit
        chosen, _ = ordered(attacks, slots, time, initial, 0.13)
        ids = np.flatnonzero(chosen >= 0)
        merit = (
            len(ids),
            sum(attacks[i].confidence for i in ids),
            -sum(abs(time[chosen[i]] - attacks[i].start) for i in ids)
            - 0.32 * 0.13 * sum(chosen[i] != 0 for i in ids),
        )
        np.testing.assert_allclose(merit, best, atol=1.0e-10)
