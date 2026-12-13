from types import SimpleNamespace

import mido
import numpy as np
import pytest

from scripts.frontier_grade import aggregate, mapped, measure
from scripts.frontier_listen import plain, write_pitch_midi


def test_overlapping_same_keys_keep_every_pitched_attack(tmp_path):
    a = SimpleNamespace(
        notes=[(0, 0.5, 69, 55), (0.1, 0.4, 69, 40), (0.5, 1.1, 69, 80), (0.1, 0.3, 60, 90)],
        program=40,
        is_drum=False,
    )
    drum = SimpleNamespace(is_drum=True, program=0, notes=[(0.2, 0.3, 44, 90)])
    values = plain(SimpleNamespace(tracks=[a, drum]))
    assert values.shape == (4, 4) and (values[:, 3] == 40).all()
    target = tmp_path / "pitch.mid"
    assert write_pitch_midi(values, target) == 4
    midi = mido.MidiFile(target)
    assert midi.ticks_per_beat == 960 and len(midi.tracks) == 3
    heard = []
    for track in midi.tracks:
        opened = {}
        now = 0
        for event in track:
            now += event.time
            if event.type == "note_on":
                assert event.note not in opened
                opened[event.note] = now
            elif event.type == "note_off":
                heard.append((opened.pop(event.note) / 1920, now / 1920, event.note))
        assert not opened
    assert sorted(heard) == sorted(tuple(row[:3]) for row in values)
    with pytest.raises(FileExistsError):
        write_pitch_midi(values, target)


@pytest.mark.parametrize("row", [(0, 1.2, 60.1), (0, -0.2, 60), (0.3, 0.3000001, 60)])
def test_bad_onsets_and_pitches_fail_closed(tmp_path, row):
    with pytest.raises(ValueError):
        write_pitch_midi([row], tmp_path / "pitch.mid")


def test_pitch_unisons_release_and_ensemble_vs_section():
    ref = np.array([[0, 1.0, 66, 8], [0, 1.0, 66, 9]])
    unknown = np.array([[0.03, 0.96, 66, 48]])
    row = measure(ref, unknown, gm=True)
    assert row["pitch50"] == [1, 1, 2]
    assert row["section50"] == [0, 1, 2]
    assert row["family50"] == [1, 1, 2]
    example = np.array([[0.05, 1.15, 66, 40], [0.055, 1.1, 66, 41], [0.01, 0.70, 66, 41]])
    matched = measure(ref, example, gm=True)
    assert matched["section50"] == [2, 3, 2]
    assert matched["section_offset50"] == [1, 3, 2]
    assert measure(ref, np.empty((0, 4)))["pitch100"] == [0, 0, 2]


def test_two_bass_programs_share_the_bass_label():
    notes = np.array([[0, 0.3, 36, p] for p in (32, 43)])
    assert mapped(notes, True)[:, 3].tolist() == [11, 11]


def test_repeated_takes_do_not_outvote_other_works():
    from scripts.frontier_grade import METRICS

    yes = {k: [1, 1, 1] for k in METRICS}
    no = {k: [0, 1, 1] for k in METRICS}
    rows = [{"work": "A", "ours": yes, "other": no}] * 3 + [{"work": "B", "ours": no, "other": yes}]
    m = aggregate(rows)["summary"]["section50"]
    assert m["difference"] == 0 and m["ours"]["mean"] == 0.5
    assert m["ours"]["recording_mean"] == 0.75 and m["wins"] == 1
    assert m["interval"] == [-1.0, 1.0]


def test_sorted_audit_agrees_with_bipartite_grade_on_repeated_and_shared_notes():
    from orchestra.grade import counts
    from scripts.frontier_check import ordered

    gen = np.random.default_rng(6251)

    def events(n):
        t = gen.integers(0, 51, n) / 100
        return np.column_stack((t, t + 0.1, gen.integers(60, 64, n), gen.integers(1, 4, n)))

    for _ in range(80):
        ref, est = events(16), events(14)
        for tol in (0.05, 0.1):
            for section in (True, False):
                assert ordered(ref, est, tol, section) == counts(ref, est, tol, section).tolist()


def test_public_comparison_uses_the_same_works_and_counts():
    import json
    from pathlib import Path

    result = json.loads(Path("benchmarks/frontier-results.json").read_bytes())
    for panel, n, groups in (("bsed", 32, 8), ("urmp", 24, 17)):
        study = result[panel]
        assert study["recordings"] == n and len(study["groups"]) == groups
        for metric in study["metrics"].values():
            for system in ("ours", "dettato", "yourmt3"):
                scored = metric[system]
                assert len(scored["by_work"]) == groups
                assert scored["mean"] == pytest.approx(np.mean(scored["by_work"]))
                if system != "ours":
                    compare = metric["paired_ours_minus"][system]
                    assert compare["difference"] == pytest.approx(
                        metric["ours"]["mean"] - scored["mean"]
                    )
                    assert compare["wins"] == sum(
                        a > b
                        for a, b in zip(metric["ours"]["by_work"], scored["by_work"], strict=True)
                    )
    for system in result["phenicx"]["public_protocol"].values():
        assert len(system["cases"]) == 4
        for metric, value in system["mean"].items():
            assert np.mean([r[metric] for r in system["cases"].values()]) == pytest.approx(value)
    assert result["independent_onset_checks"] == 896
