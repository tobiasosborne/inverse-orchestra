"""Small, independent fixtures for the homophonic decoder."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from orchestra.chorale import attacks, decode, follow
from orchestra.chorale_print import musicxml
from orchestra.chorale_timbre import exposed
from orchestra.pulse import Q


@pytest.mark.parametrize("transpose", [-7, 0, 3])
def test_unison_follows_both_neighbours(transpose):
    # First chord is neutral between the two possible unisons. The next
    # chord determines which of the two pitches must be doubled.
    def solve(last):
        meta = np.array(
            [
                [t, t + 0.42, p + transpose, 0, 0.8]
                for t, pitches in [(0, [72, 66, 60]), (0.5, [72, 60]), (1, last)]
                for p in pitches
            ],
            float,
        )
        repair = np.ones(len(meta))
        path = follow(attacks(meta, repair), meta, repair, 0.5, 3)
        return (meta[path[1], 2] - transpose).tolist()

    assert solve([74, 71, 61]) == [72, 72, 60]
    assert solve([74, 62, 61]) == [72, 60, 60]


def test_continuation_and_false_duplicate():
    m = np.array(
        [
            [0, 0.47, 70],
            [0, 0.94, 60],
            [0.5, 0.96, 72],
            [0.51, 0.94, 72],
            [1, 1.4, 74],
            [1, 1.4, 60],
        ],
        float,
    )
    repair = np.ones(len(m))
    path = follow(attacks(m, repair), m, repair, 0.5, 2)
    assert path[:, 1].tolist() == [1, 1, 5]
    assert m[path[:, 0], 2].tolist() == [70, 72, 74]


def test_weak_peak_can_restore_reattack():
    m = np.array([[t, t + 0.45, p, 0, 0.65] for t in (0, 0.5, 1) for p in [76, 65, 48]], float)
    repair = np.ones(len(m))
    repair[4] = 0
    assert follow(attacks(m, repair), m, repair, 0.5, 3)[1].tolist() == [3, 4, 5]


def test_trio_in_three_without_pickup(tmp_path):
    times = np.arange(9) * 0.5 + 0.2
    m = np.array([[t, t + 0.44, p, 0, 0.8] for t in times for p in [79, 64, 48]], float)
    b = np.full((2, 250), -5.0)
    b[0, 10::25] = 5.0
    b[1, 10::75] = 5.0
    d = {
        "meta": m,
        "repair": np.ones(len(m)),
        "beat": b,
        "instruments": ["flute", "viola", "cello"],
        "prob": np.tile(np.eye(3), (9, 1)),
    }
    score, info = decode(d)
    assert info["parts"] == ["Flute", "Viola", "Cello"]
    assert info["meter"] == 3 and info["pickup"] == 0 and not info["fermata"]
    assert score.grid.bars.tolist() == [0, 3 * Q, 6 * Q, 9 * Q]
    musicxml(score, info, tmp_path / "trio.musicxml")
    root = ET.parse(tmp_path / "trio.musicxml")
    assert len(root.findall(".//pitch")) == 27
    assert not root.findall(".//fermata")


def test_harmonic_mask_rejects_unisons_and_shared_partials():
    assert not exposed(64, [64]).any()
    assert exposed(57, [69])[:6].tolist() == [True, False, True, False, True, False]


def test_performer_order_carries_no_part_information():
    from orchestra.chorale import identify, roster_ids
    from orchestra.chorale_parts import CATALOG

    names = ["Clarinet", "French Horn", "Trumpet"]
    channels = ["clarinet", "french_horn", "trumpet"]
    m = np.array([[0, 0.5, 76], [0, 0.5, 61], [0, 0.5, 56]])
    probs = np.eye(3)[[2, 0, 1]]
    for order in [names, names[::-1]]:
        result = identify(np.array([[0, 1, 2]]), m, probs, channels, roster_ids(order))
        assert [CATALOG[k].name for k in result] == ["Trumpet", "Clarinet", "Horn"]
    with pytest.raises(ValueError, match="distinct"):
        roster_ids(["Horn", "French horn"])


def test_anticipatory_entry_preserves_original_times():
    from orchestra.chorale import align_entry

    m = np.array([[0, 0.45, 48], [0.18, 0.5, 67], [0.19, 0.48, 62], [0.6, 1, 64]])
    groups = attacks(m, np.ones(4))
    aligned = align_entry(groups, m, 0.5, 3)
    assert len(aligned) == 2 and len(aligned[0].strong) == 3
    assert m[aligned[0].strong[0], 0] == 0
    m[0, 1] = 0.15
    assert align_entry(groups, m, 0.5, 3) == groups


def test_timbre_without_visible_partials_uses_network(tmp_path):
    import soundfile as sf

    from orchestra.chorale_timbre import classify

    wav = tmp_path / "test.wav"
    sf.write(wav, np.zeros(16000), 16000)
    bank = tmp_path / "library.npz"
    np.savez(bank, Clarinet=np.ones((1, 33)), Horn=np.ones((1, 33)))
    data = {
        "instruments": ["clarinet", "french_horn"],
        "prob": np.eye(2)[[1, 0]],
        "meta": np.array([[0, 0.4, 60], [0, 0.4, 60]]),
    }
    r = classify(wav, np.array([[0, 1]]), data, bank)
    assert r["usable_notes"] == [0, 0]
    assert r["combined"] == ["Horn", "Clarinet"]


def test_short_bass_overlap_can_prevent_unplayable_voice_swap():
    m = np.array(
        [
            [0, 0.8, 74],
            [0, 0.37, 65],
            [0, 0.78, 60],
            [0, 0.45, 38],
            [0.4, 0.78, 67],
            [0.8, 1.56, 72],
            [0.8, 1.56, 64],
            [0.8, 1.56, 60],
            [0.8, 1.56, 40],
        ],
        float,
    )
    repair = np.ones(len(m))
    path = follow(attacks(m, repair), m, repair, 0.8, 4)
    assert path[1].tolist() == [0, 4, 2, 3]
