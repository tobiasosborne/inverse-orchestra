"""Small tonal passages, adversarial changes and authentic exporter checks."""

import json
from collections import Counter
from dataclasses import replace
from itertools import product
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from experiments.orthography import FORMAT, Model, load, propose, rekey
from experiments.orthography.decode import path
from experiments.orthography.evidence import Evidence, distributions, features, logits
from experiments.provenance import file_sha256
from scripts.orthography_inputs import simulate
from scripts.orthography_prepare import parse_part, separate
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.engraving.lily import source
from symphony.engraving.pitch import NATURALS, STEPS
from symphony.engraving.rhythm import Layout
from symphony.score import Attack, Bar, Chair, Score, Written


def passage(length=12):
    bars, attacks, notes = [], [], []

    def add(t, d, p, c):
        notes.append(Written(len(attacks), t, t + d))
        attacks.append(Attack(t / 48, (t + d) / 48, p, Chair(c), 75, 0.9, 0.9))

    for j, key in enumerate([2] * length + [-3] * length):
        t = j * 96
        bars.append(Bar(t, t + 96, 4, 4, 1, "minor"))
        root = (7 * key + 6) % 12 - 6
        for i, k in enumerate([0, 2, 4, 5, 7, 9, 11, 12]):
            add(t + i * 12, 12, 72 + root + k, 2)
        add(t, 48, 48 + root, 10)
        add(t + 48, 48, 55 + root, 10)
    add(length * 96 - 24, 48, 64, 9)
    end = length * 192
    return Score(tuple(bars), ((0, 0.0), (end, end / 48)), tuple(attacks), tuple(notes))


def test_tied_modulation_changes_only_keys_and_modes(tmp_path):
    staff = passage()
    updated = rekey(staff)
    assert [b.fifths for b in updated.bars] == [2] * 12 + [-3] * 12
    assert {b.mode for b in updated.bars} == {"major"}
    assert replace(updated, bars=staff.bars) == staff
    assert updated.attacks is staff.attacks and updated.notes is staff.notes
    poisoned = replace(staff, bars=tuple(replace(b, fifths=-7) for b in staff.bars))
    assert rekey(poisoned) == updated
    for written in (True, False):
        xml = write_musicxml(updated, tmp_path / f"{written}.musicxml", written=written)
        audit_musicxml(updated, xml, written=written)
        midi = write_midi(updated, tmp_path / f"{written}.mid", playback=written)
        audit_midi(updated, midi, playback=written)
    result = source(Layout(updated), title="Example", composer="", subtitle="")
    assert r"\key d \major" in result and r"\key ees \major" in result


def test_silence_percussion_and_partial_evidence_are_safe():
    base = passage()
    short = replace(base, notes=(base.notes[0], base.notes[1]))
    assert rekey(short) is short
    drum = replace(base.attacks[0], chair=Chair(18), pitch=36)
    alone = replace(base, notes=(base.notes[0],), attacks=(drum,))
    model = Model(np.zeros((9, 12)), np.zeros(99))
    assert propose(alone, model) == (None,)
    assert rekey(alone, model) == alone
    empty = replace(alone, notes=(), attacks=())
    assert rekey(empty, model) is empty


def test_every_advisory_spelling_has_its_original_sounding_pitch(tmp_path):
    rng = np.random.default_rng(16)
    raw = {
        "format": FORMAT,
        "profile": rng.normal(size=(9, 12)).tolist(),
        "spelling": rng.normal(size=99).tolist(),
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(raw))
    model = load(path, file_sha256(path))
    with pytest.raises(ValueError, match="checkpoint"):
        load(path, "0" * 64)
    s = rekey(passage(), model)
    proposals = propose(s, model)
    for (n, a), (step, alter, octave) in zip(s.rows(), proposals, strict=True):
        assert abs(alter) <= 2
        assert NATURALS[STEPS.index(step)] + 12 * (octave + 1) + alter == a.pitch


def test_minimum_run_path_beats_a_single_bar_excursion():
    scores = np.zeros((18, 15))
    scores[:9, 2] = 5
    scores[9:, 11] = 5
    scores[4, 14] = 12
    assert path(scores, price=2).tolist() == [2] * 9 + [11] * 9
    scores = np.random.default_rng(11).normal(size=(6, 15))
    result = path(scores, price=0.25, minimum=3)

    def score(i, j):
        return (
            scores[:3, i].sum()
            + scores[3:, j].sum()
            - (0.25 * (1 + 0.03 * abs(i - j)) if i != j else 0)
        )

    assert score(result[0], result[-1]) == pytest.approx(
        max(score(i, j) for i, j in product(range(15), repeat=2))
    )


def test_semitone_rotation_and_noisy_copy_preserve_source():
    data = Evidence.from_score(passage())
    weights = np.random.default_rng(8).normal(size=(9, 12))
    h = logits(features(distributions(data)[0]), weights)
    notes = data.notes.copy()
    notes[:, 2] += 2
    moved = logits(features(distributions(Evidence(data.meter, notes))[0]), weights)
    np.testing.assert_allclose(moved, np.roll(h, 2, axis=1), atol=1.0e-9)
    original = notes[:, :4].copy()
    a, tr = simulate(data.meter, original, "thin")
    b, t = simulate(data.meter, original, "thin")
    np.testing.assert_array_equal(a.notes, b.notes)
    np.testing.assert_array_equal(tr, t)
    assert (tr < 0).any()
    np.testing.assert_array_equal(original, notes[:, :4])


def test_xml_tie_keeps_initial_spelling_and_split_ownership():
    xml = ET.fromstring("""<part><measure>
    <attributes><divisions>1</divisions><time><beats>2</beats><beat-type>4</beat-type></time>
    <key><fifths>-2</fifths></key></attributes>
    <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch>
    <duration>2</duration><tie type="start"/></note></measure>
    <measure><attributes><key><fifths>2</fifths></key></attributes>
    <note><pitch><step>A</step><alter>1</alter><octave>4</octave></pitch>
    <duration>2</duration><tie type="stop"/></note></measure></part>""")
    bars, notes = parse_part(xml, 0, Counter())
    assert [x[1] for x in bars] == [-2, 2]
    assert len(notes) == 1 and notes[0][2] == 96 and notes[0][-1] == 6
    rows = [
        {"role": "test", "composer": "a", "fingerprint": "f1"},
        {"role": "fit", "composer": "a", "fingerprint": "f2"},
        {"role": "fit", "composer": "b", "fingerprint": "f1"},
    ]
    separate(rows)
    assert "exclude" not in rows[0] and all("exclude" in r for r in rows[1:])
