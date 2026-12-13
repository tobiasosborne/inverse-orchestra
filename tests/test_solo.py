import numpy as np
import pytest

from scripts.solo_read import sources
from symphony.engraving import audit_midi, audit_musicxml, write_midi, write_musicxml
from symphony.score import Attack, Bar, Chair, Score, Written
from symphony.solo import replace_singer


def example():
    return Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.25), (96, 2.25)),
        (
            Attack(0.25, 1.25, 61, Chair(12), 65, 0.9, 0.9),
            Attack(0.75, 2.0, 55, Chair(10), 72, 0.9, 0.9),
            Attack(1.0, 1.4, 48, Chair(13), 60, 0.8, 0.8),
            Attack(0.3, 1.0, 67, Chair(8), 64, 0.7, 0.5),
        ),
        (Written(0, 0, 48), Written(1, 24, 84), Written(2, 36, 54)),
    )


def test_keep_background_identity_and_join_legato(tmp_path):
    source = example()
    tones = [(0.25, 0.79, 62, 0.7), (0.79, 1.3, 64, 0.6), (1.6, 2.2, 68, 0.4)]
    solo, all_parts, record = replace_singer(source, tones, np.ones(155))
    assert record["original_orchestral_indices"] == [1, 3]
    assert record["removed_vocal_indices"] == [0, 2]
    assert all_parts.attacks[:2] == (source.attacks[1], source.attacks[3])
    assert all_parts.notes[0] == Written(0, 24, 84)
    assert len(solo.notes) == len(tones)
    assert solo.notes[0].stop == solo.notes[1].start
    assert solo.notes[1].stop < solo.notes[2].start
    xml = write_musicxml(all_parts, tmp_path / "ensemble.musicxml")
    midi = write_midi(all_parts, tmp_path / "ensemble.mid")
    assert audit_musicxml(all_parts, xml)["attacks"] == 4
    assert audit_midi(all_parts, midi)["attacks"] == 4


def test_repeated_pitch_occupies_distinct_slots_and_clipped_attack_remains_in_audit():
    rows = [(0.26, 0.41, 60, 0.85), (0.41, 0.6, 60, 0.9), (2.7, 3.0, 65, 0.7)]
    solo, _, report = replace_singer(example(), rows, np.ones(151))
    assert report["unplaced"] == [2]
    assert len(solo.notes) == 2 and len(solo.attacks) == 3
    assert solo.notes[1].start > solo.notes[0].start
    with pytest.raises(ValueError):
        replace_singer(example(), [rows[0], rows[0]], np.ones(151))


def test_absent_voice_and_offline_source_boundary(monkeypatch):
    from types import SimpleNamespace

    from scripts import movement_read

    cache = SimpleNamespace(path=lambda view, key: movement_read.CACHE / (view.name + key))
    monkeypatch.setattr(movement_read, "Views", lambda: cache)

    solo, _, report = replace_singer(example(), [], np.ones(155))
    assert not solo.notes and report["written"] == 0
    assert not any(
        token in p
        for p in sources()
        for token in ("urlicht", "grade", "mahler", "grading", "/fetch.", "reference", "test/")
    )
