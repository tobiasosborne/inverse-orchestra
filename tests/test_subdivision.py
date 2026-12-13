"""Simultaneous straight and ternary figures on an identical, nonlinear clock."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from experiments.subdivision import revise
from experiments.subdivision.rhythm import sequence
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import PPQ, Attack, Bar, Chair, Score, Written


def conflicting(meter=(3, 8), *, figures=(3, 2), jitter=0, seed=5):
    n, d = meter
    width = 4 * PPQ // d
    ticks = np.arange(4 * n + 1) * width
    rng = np.random.default_rng(seed)
    t = np.r_[0, np.cumsum(rng.uniform(0.52, 0.68, 4 * n))] + 0.15
    bars = tuple(Bar(i * n * width, (i + 1) * n * width, n, d) for i in range(4))
    attacks, notes, correct = [], [], {}
    for k, count in enumerate(figures):
        hop = width // count
        for i in range(4 * n * count):
            start = i * hop
            v = float(np.interp(start, ticks, t)) + rng.normal(0, jitter)
            q = round(start / 3) * 3
            end = round((start + hop) / 3) * 3
            if end <= q:
                raise ValueError("The artificial straight grid cannot represent the fixture")
            ix = len(notes)
            correct[ix] = (start, start + hop)
            attacks.append(Attack(v, v + 0.32 / count, 62 + k, Chair(8, k + 1), 82, 0.9, 0.8, ix))
            notes.append(Written(ix, q, end))
    return Score(
        bars,
        tuple(zip(ticks.tolist(), t.tolist(), strict=True)),
        tuple(attacks),
        tuple(sorted(notes, key=lambda m: (m.start, m.attack))),
    ), correct


def values(s):
    return {n.attack: (n.start, n.stop) for n in s.notes}


@pytest.mark.parametrize("meter", [(3, 8), (3, 4), (4, 4), (6, 8)])
def test_two_against_three_on_different_desks(meter, tmp_path):
    original, target = conflicting(meter)
    result, report = revise(original)
    assert values(original) != target
    assert result.clock == original.clock and result.bars == original.bars
    assert result.attacks == original.attacks
    assert values(result) == target
    assert report["pulse_counts"]["thirds"] == 4 * meter[0]
    assert report["pulse_counts"]["straight"] == 4 * meter[0]
    assert result == revise(result)[0]
    result.validate_evidence(0.135)
    xml = write_musicxml(result, tmp_path / "edit.musicxml")
    assert b"<time-modification>" in xml.read_bytes()
    audit_musicxml(result, xml)
    audit_midi(result, write_midi(result, tmp_path / "edit.mid"))


def test_viterbi_agrees_with_global_enumeration():
    cost = np.random.default_rng(411).normal(0, 1.8, (6, 3))

    def criterion(v):
        return sum(cost[np.arange(len(v)), v]) + 0.75 * np.count_nonzero(np.diff(v))

    best = sequence(cost, 0.75)
    assert criterion(best) == pytest.approx(
        min(criterion(np.array(p)) for p in product(range(3), repeat=6))
    )
    with pytest.raises(ValueError):
        sequence(cost, -0.1)


def test_four_note_runs_and_isolated_anticipation_cannot_move_a_whole_beat():
    original, _ = conflicting((3, 8), figures=(4, 2, 1), jitter=0.005)
    attacks = list(original.attacks)
    attacks[13] = replace(attacks[13], start=attacks[13].start + 0.04)
    original = replace(original, attacks=tuple(attacks))
    revised, info = revise(original)
    assert revised is original
    assert info["moved"] == 0


def test_jittered_triplets_do_not_erase_a_same_key_repetition():
    s, target = conflicting((4, 4), figures=(6, 4), jitter=0.012)
    out, _ = revise(s)
    assert len(out.notes) == len(s.notes)
    assert sum(values(out)[k] == span for k, span in target.items()) / len(target) > 0.88
    out.validate_evidence(0.135)
    assert revise(replace(s, notes=()))[1]["moved"] == 0
    with pytest.raises(ValueError):
        revise(s, tolerance=0)


def test_editions_keep_inventory_and_fail_closed_when_identity_changes(tmp_path):
    from scripts.subdivision_predict import MAIN, fixed, issue

    score, _ = conflicting()
    file = tmp_path / "source.json"
    score.save(file)
    for name in MAIN:
        record = issue((file, name, tmp_path / name, "fixture"))
        assert not record[2]
        fixed(score, Score.load(tmp_path / name / "ledger.json"))
    with pytest.raises(ValueError):
        fixed(score, replace(score, notes=score.notes[1:]))


def test_grade_counts_failures_as_zero_and_weights_each_work_equally():
    from scripts.subdivision_grade import summarize
    from scripts.subdivision_predict import MAIN

    rows = []
    for work in ("a", "a", "b"):
        row = {"work": work, "results": {}}
        for name in MAIN:
            failure = work == "b" and name == "desk"
            m = {
                "onsets": 0 if failure else 1,
                "correct": 0 if failure else 1,
                "predicted": 0 if failure else 1,
                "reference": 1,
            }
            row["results"][name] = {"metrics": {"named": m}}
            if failure:
                row["results"][name]["failure"] = "simulated"
        rows.append(row)
    result = summarize(rows, "named")
    assert result["original"]["macro_span"] == 1
    assert result["desk"]["macro_onset"] == 0.5
    assert result["desk"]["macro_span"] == 0.5
    assert result["desk"]["failures"] == 1 and result["desk"]["reference"] == 3
