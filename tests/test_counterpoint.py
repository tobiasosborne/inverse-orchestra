from types import SimpleNamespace

import numpy as np
import pytest

from experiments.counterpoint.calibration import adapt, calibrated_pitch, self_support, transpose
from experiments.counterpoint.rhythm import select, support
from experiments.quartet.clock import Path as Pulse
from scripts import counterpoint_grade as grader
from scripts import counterpoint_round as runner


def notes(cents):
    p = np.repeat([37, 49, 56, 63, 70, 77], 3)
    a = np.arange(len(p)) * 0.3
    return {
        "meta": np.column_stack([a, a + 0.25, p]),
        "repair": np.ones(len(a)),
        "tuning": np.array([cents, 0.8, 0.0, 1.0]),
        "hidden": np.ones((len(a), 8)),
        "emb": np.ones((len(a), 4)),
    }


def test_adjacent_standard_changes_the_note_name_without_moving_frequency():
    d = notes(-46)
    shift, prob = calibrated_pitch(d)
    assert shift == -1 and prob.argmax() == 0
    z = transpose(d, shift)
    np.testing.assert_allclose(
        z["meta"][:, 2] + z["tuning"][0] / 100, d["meta"][:, 2] + d["tuning"][0] / 100
    )
    assert calibrated_pitch(notes(10))[0] == 0
    with pytest.raises(ValueError):
        transpose(d, 2)


def test_desk_support_excludes_the_current_note():
    d = notes(2.0)
    n = len(d["meta"])
    prior = np.tile(np.array([0.6, 0.2, 0.1, 0.1]), (n, 1))
    np.testing.assert_allclose(adapt(d, prior).sum(1), 1)
    np.testing.assert_array_equal(adapt(d, prior, 0), prior)
    mask = 1.0 - np.eye(n)
    before = self_support(d["emb"], mask, prior)
    prior[0] = prior[0][::-1]
    after = self_support(d["emb"], mask, prior)
    np.testing.assert_allclose(before[0], after[0])


def test_agreement_on_bar_length_supports_only_compatible_grids():
    paths = [Pulse((3, 4), 2, np.arange(7)), Pulse((2, 4), 3, np.arange(7))]
    clock = SimpleNamespace(
        meters=((2, 4),) * 3, score=0.0, bars=np.array([0, 2, 4, 6]), time=lambda v: v
    )
    votes = support(paths, [clock])
    np.testing.assert_allclose(votes, [0, 1])
    prior = np.array([1.0, 0.0])
    assert select(paths, prior, prior, votes, bonus=2) == paths[1]


def test_grader_checks_seal_before_materializing_references(monkeypatch, tmp_path):
    def invalid(_):
        raise ValueError("Broken seal")

    monkeypatch.setattr(grader, "verify", invalid)
    monkeypatch.setattr(grader, "REFERENCES", tmp_path / "labels")
    monkeypatch.setattr(grader, "archive", lambda: pytest.fail("Opened archive"))
    with pytest.raises(ValueError, match="seal"):
        grader.grade("tampered")
    assert not (tmp_path / "labels").exists()


def test_finished_run_cannot_be_overwritten(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "OUT", tmp_path)
    with pytest.raises(FileExistsError):
        runner.run()


def test_doubled_chord_ties_crossing_a_spine_split(tmp_path):
    from scripts.counterpoint_reference import read

    p = tmp_path / "split.krn"
    body = """**kern **kern **kern **kern
*staff1 *staff2 *staff3 *staff4
*M4/4 *M4/4 *M4/4 *M4/4
*k[] *k[] *k[] *k[]
1c 1d 1e [1F+[1A
= = = =
* * * *^
1d 1e 1f 2A] 1F]
. . . 2G .
* * * *v *v
== == == ==
*- *- *- *-
""".replace(" ", "\t").replace("+", " ")
    p.write_text(body)
    notes = read(p)["Cello"]["notes"]
    assert sorted((a, b, p) for a, b, p, *_ in notes) == [(0, 6, 57), (0, 8, 53), (6, 2, 55)]
    p.write_text(body.replace("2A]", "2F]"))
    with pytest.raises(ValueError, match="ambiguous"):
        read(p)
