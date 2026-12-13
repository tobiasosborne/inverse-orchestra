"""Small pressure and Fourier controls without any player bank or checkpoint."""

import numpy as np
import pytest

from scripts.miniature import choose, describe, loss, pitch
from symphony.score import Attack, Bar, Chair, Score, Written


def sound(key):
    t = np.arange(4096) / 12000.0
    x = np.sin(2 * np.pi * t * 440 * 2 ** ((key - 69) / 12))
    return np.column_stack([x, 0.85 * x])


def test_polarity_changes_waveform_error_but_leaves_fourier_magnitude_alone():
    excerpt = sound(70)
    same = describe(excerpt)
    assert loss(same, same) == {"wave": 0, "spectrum": 0, "joint": 0}
    assert loss(same, describe(-excerpt)) == pytest.approx({"wave": 4, "spectrum": 0, "joint": 2})
    with pytest.raises(ValueError):
        loss(same, describe(excerpt[:-1]))
    with pytest.raises(ValueError):
        describe(excerpt[:, 0])


def test_recover_tone_across_entire_instrument_range_without_hidden_letter():
    raw = Score(
        (Bar(0, 96, 4, 4),),
        ((0, 0.0), (96, 2.0)),
        (Attack(0, 0.5, 70, Chair(1), 68, 0.7, 0.7),),
        (Written(0, 0, 24),),
    )
    original = raw.with_spellings([("B", -1, 4)])
    masked = pitch(original, 0, 58)
    assert masked.notes[0].spelling is None

    def synth(score):
        return sound(score.attacks[0].pitch)

    best, table = choose(masked, 0, {"one": synth(raw), "two": sound(82)}, synth)
    assert set(best["one"].values()) == {70} and set(best["two"].values()) == {82}
    assert [r["pitch"] for r in table] == list(range(58, 92))
    assert pitch(masked, 0, 70) == raw
    with pytest.raises(ValueError):
        pitch(masked, 0, 57)
