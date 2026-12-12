"""Small acoustic fixtures without any real recordings or checkpoint files."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.beating import NAMES
from experiments.chamber.continuity import Linear
from experiments.chamber.doubling import vacancies
from experiments.chamber.inventory import VOCABULARY, voice_count
from experiments.chamber.length import interpret
from experiments.chamber.model import FEATURES, load, pack
from experiments.chamber.profile import Tone
from experiments.chamber.trajectory import chairs, trace
from experiments.provenance import file_sha256
from scripts.chamber_fit import second_targets
from symphony.score import Attack, Bar, Chair, Score, Written


class Bank:
    digest = "b" * 64

    def template(self, name, pitch, velocity, phase):
        return np.array([440.0, 880.0]), np.array([0.81, 0.19])


def example():
    seats = chairs(VOCABULARY)
    names = [
        "french_horn" if s.section == 4 else s.part.name.lower().replace(" ", "_") for s in seats
    ]
    names += [str(i) for i in range(73 - len(names))]
    n = 14
    starts = np.repeat(np.arange(n // 2) * 0.5, 2)
    notes = np.column_stack([starts, starts + 0.4, np.tile([72, 45], n // 2)])
    votes = np.zeros((n, 3, len(names)))
    votes[::2, :, names.index("violin")] = 1.0
    votes[1::2, :, names.index("cello")] = 1.0
    meta = np.ones((n, 12))
    meta[:, :3] = notes
    d = {
        "notes": notes,
        "observed": np.ones((n, 3), bool),
        "stats": np.ones((n, 3, 5)),
        "votes": votes,
        "names": np.array(names),
        "emb": np.ones((n, 3, 32)) * 0.1,
        "hidden": np.ones((n, 176)),
        "meta": meta,
        "shape": np.zeros((n, 24)),
        "local": np.ones((n, 108)) * 0.1,
        "local_sections": np.zeros((n, 12, 16)),
        "beating": np.zeros((n, len(NAMES))),
        "env": np.ones(180),
    }
    model = {k: Linear((0.0,) * f, -4 if k == "second" else 4) for k, f in FEATURES.items()}
    params = pack(model, np.zeros((128, 12, 269)), np.zeros((12, 303)), Bank.digest)
    return d, params


def test_all_arms_ignore_roster_order_and_agree_on_fixed_pitches(tmp_path):
    d, arrays = example()
    path = tmp_path / "test.npz"
    np.savez(path, **arrays)
    reader = load(path, file_sha256(path), bank=Bank())
    left = dict(reader.proposals(d, chairs([8, 10])))
    right = dict(reader.proposals(d, chairs([10, 8])))
    assert left == right
    assert {k for k in left} >= {
        "shared",
        "adapted",
        "permuted",
        "opening",
        "other",
        "portfolio",
        "unisons",
    }
    expected = [tuple(r) for r in d["notes"]]
    for result in left.values():
        assert [(a.start, a.end, a.pitch) for a in result] == expected
    assert [a.part for a in left["adapted"]] == [8, 10] * 7
    assert voice_count(d) == 2
    alone, ranked = reader.anonymous(d)
    assert ranked[0][0] == (8, 10) and alone == left["unisons"]


def test_model_rejects_hash_schema_or_nonfinite_controls(tmp_path):
    _, arrays = example()
    path = tmp_path / "reader.npz"
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="Unverified"):
        load(path, "0" * 64, bank=Bank())
    for name, value in (
        ("beating", np.array(["wrong"])),
        ("note", np.ones(7)),
        ("link", np.array([np.nan])),
    ):
        np.savez(path, **{**arrays, name: value})
        with pytest.raises(ValueError):
            load(path, file_sha256(path), bank=Bank())


def test_motion_anchor_excludes_nearby_onsets():
    here = np.array([0.0, 0.20, 3.0])
    observed = np.array([[1.0, 0.0], [1, 0], [0.0, 1.0]])
    tone = Tone(
        observed, np.tile([[[1.0, 0.0]]], (3, 1, 1)), observed, np.array([60] * 3), here, np.ones(3)
    )
    owners = np.zeros(3, int)
    spectrum, identity = tone.evaluate(tone.summaries(owners), exclude=owners)
    assert np.array_equal(identity, np.zeros_like(identity))
    assert spectrum[0, 0] < 1 and spectrum[-1, 0] == 0.0
    # A distant matching attack is valid evidence.
    longer = replace(tone, times=np.array([0.0, 2.0, 4.0]))
    assert longer.evaluate(longer.summaries(owners), exclude=owners)[1][0, 0] > 0.0


def test_distinct_voices_precede_crossing_prior():
    d, _ = example()
    scores = np.zeros((len(d["notes"]), 2))
    assert trace(d, scores).tolist() == [0, 1] * 7
    # The lowest part cannot be assigned a second pitch exactly on top of its first.
    path = trace(d, scores)
    assert not len(vacancies(d, chairs([8, 10]), path, np.ones(len(path), bool))[0])
    with pytest.raises(ValueError):
        chairs([True, 8])
    with pytest.raises(ValueError):
        trace(d, scores, width=0)


def test_second_labels_consume_each_reference_once_and_exclude_repetitions():
    seats = chairs([8, 8])
    a = Attack(1.0, 1.4, 64, seats[0], 76, 0.8, 0.8)
    repeat = replace(a, start=1.063)
    other = replace(repeat, chair=seats[1])
    notes = np.array([[1.0, 1.4, 64], [1.062, 1.3, 64]])
    assert not second_targets(notes[:1], (a, repeat), seats).any()
    assert not second_targets(notes, (a, other), seats).any()
    assert second_targets(notes[:1], (a, other), seats).tolist() == [[True, True]]
    assert not second_targets(notes[:1], (replace(a, end=1.04), other), seats).any()


def test_repeated_gate_distinguishes_an_isolated_accent_from_a_pattern():
    bars = (Bar(0, 96, 4, 4), Bar(96, 192, 4, 4))
    notes = tuple(Written(i, 24 * i, 24 * (i + 1)) for i in range(8))

    def make(holds):
        heard = tuple(Attack(i, i + h, 60, Chair(8), 64, 0.75, 0.9) for i, h in enumerate(holds))
        return Score(bars, ((0, 0.0), (192, 8.0)), heard, notes)

    connected = make([0.5] + [0.98] * 7)
    short = make([0.5] * 8)
    assert interpret(connected).notes[0].stop == 24
    assert interpret(short).notes[0].stop == 12
    assert [n.start for n in interpret(short).notes] == [n.start for n in notes]
    assert interpret(replace(short, notes=notes[::-1])) == interpret(short)
