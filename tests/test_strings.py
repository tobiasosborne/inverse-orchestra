"""Small synthetic invariants independent of development/test audio."""

import numpy as np

from orchestra.chorale_parts import CATALOG
from strings.audio import Tone
from strings.inverse import fit
from strings.notes import statements
from strings.players import label_ids, roster, track


def tone(i, start, stop, p):
    return Tone(i, start / 12, stop / 12, p, 1, 0.9, start, stop)


def test_two_violins_unordered_and_silent_desks():
    notes = [tone(0, 0, 24, 46), tone(1, 6, 24, 59), tone(2, 12, 24, 69), tone(3, 18, 24, 76)]
    probs = np.eye(3)[[2, 1, 0, 0]]
    players = ["Viola", "Violin", "Cello", "Violin"]
    ids, _ = roster(notes, probs, players)
    assert ids == roster(notes, probs, players[::-1])[0]
    assert [CATALOG[k].name for k in label_ids(ids)] == ["Violin I", "Violin II", "Viola", "Cello"]
    result = track(notes, ids, probs, [None] * 4)
    assert [result[i] for i in range(4)] == [3, 2, 1, 0]


def test_two_attacks_in_unison_are_distinct():
    notes = [tone(0, 0, 12, 76), tone(1, 0, 12, 64), tone(2, 12, 24, 71), tone(3, 12, 24, 71)]
    assigned = track(notes, (0, 0), np.tile([1, 0, 0], (4, 1)), [None, None])
    assert len(assigned) == 4 and assigned[2] != assigned[3]


def test_crossing_never_reassigns_sustained_player():
    notes = [tone(0, 0, 36, 71), tone(1, 0, 12, 56), tone(2, 12, 24, 72), tone(3, 24, 36, 57)]
    probs = np.eye(3)[[0, 1, 1, 1]]
    assigned = track(notes, (0, 1), probs, [None, None])
    assert assigned[1] == assigned[2] == assigned[3] != assigned[0]


def test_parallel_evidence_is_transposition_equivariant():
    pattern = [60, 64, 62, 60, 67, 65, 58, 66, 59]
    for base in (-5, 3):
        notes = [
            tone(i, 6 * i, 6 * i + 6, base + p + shift)
            for i in range(18)
            for p in (pattern[i % 9], pattern[i % 9] - 12)
            for shift in [4 * (i // 9)]
        ]
        links, match = statements(notes, np.arange(19) * 6)
        assert match["lag"] == 9 and match["shift"] == 4 and links[0] == [(54, 4)]


def test_synthesis_loss_is_measured_on_both_domains():
    t = np.arange(4096) / 16000
    bank = np.array([np.sin(2 * np.pi * f * t) for f in (220, 330)], np.float32)
    y = 0.72 * bank[0] + 1.17 * bank[1]
    gains, history = fit(y, bank)
    assert np.allclose(gains, [0.72, 1.17], atol=0.02)
    assert np.all(np.diff([q["total"] for q in history]) < 0)
    assert (
        history[-1]["pcm"] < history[0]["pcm"]
        and history[-1]["magnitude"] < history[0]["magnitude"]
    )


def test_key_order_rests_and_grace_change_strict_grade():
    from copy import deepcopy
    from fractions import Fraction as F

    from scripts.strings_grade import compare, empty

    data = {}
    for k, p in [("Violin I", 75), ("Violin II", 68)]:
        track = data[k] = empty()
        track["notes"] = [(0, F(1, 2), p, 36, 0, 0)]
        track["bars"] = [("3/4", 0, 3)]
        track["rests"] = [(F(1, 2), F(5, 2))]
    assert compare(data, data)["strict"]
    out = deepcopy(data)
    out["Violin II"], out["Violin I"] = out["Violin I"], out["Violin II"]
    result = compare(data, out)
    assert result["written"]["correct"] == 2 and result["written_part"]["correct"] == 0
    assert not result["strict"]
    for key in ["bars", "rests", "graces"]:
        out = deepcopy(data)
        out["Violin I"][key] = [(0, 0, 61, 28)] if key == "graces" else []
        if key == "bars":
            out["Violin I"][key] = [("3/4", 1, 3)]
        assert not compare(data, out)["strict"]


def test_rational_kern_with_tie_split_and_graces(tmp_path):
    from fractions import Fraction as F

    from scripts.strings_grade import kern

    rows = []
    for s in (
        "**kern",
        "*staff#",
        "*M2/4",
        "*k[]",
        "=1",
        "[2d",
        "=",
        "16qqe",
        "16qqf",
        "4d]",
        "16.g",
        "32a",
        "8r",
        "==",
        "*-",
    ):
        rows.append(
            "\t".join(
                s.replace("#", str(i)) + "\t" + ("**dynam" if s == "**kern" else ".")
                for i in [4, 3, 2, 1]
            )
        )
    f = tmp_path / "test.krn"
    f.write_text("\n".join(rows))
    score = kern(f)
    for t in score.values():
        assert [n[1] for n in t["notes"]] == [3, F(3, 8), F(1, 8)]
        assert len(t["graces"]) == 2
        assert t["rests"] == [(F(7, 2), F(1, 2))]
