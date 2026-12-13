from fractions import Fraction

from scripts.andante_stages import stages


def test_spelling_and_duration_loss_separate_preserving_duplicates():
    rows = [
        {
            "part": "A",
            "bar": 1,
            "pitch": 61,
            "offset": "0",
            "duration": "1/2",
            "step": "C",
            "alter": 1,
            "octave": 4,
        }
    ]
    cells = [{"part": "A", "bar": 1, "meter": [4, 4]}, {"part": "B", "bar": 1, "meter": [4, 4]}]
    r = {"events": rows * 2, "coverage": cells}
    played = {
        "part": "A",
        "bar": 1,
        "pitch": 61,
        "offset": Fraction(0),
        "spelling": ("D", -1, 4),
        "duration": Fraction(1, 2),
    }
    v = played | {"spelling": ("C", 1, 4), "duration": Fraction(1, 3)}
    notes = [played, v, v, played | {"bar": 2}]
    result = stages(r, notes, {("A", 1): (4, 4)})
    assert result["overall"] == {
        "pitch_in_bar": 2,
        "onset": 2,
        "meter": 2,
        "duration": 1,
        "spelled_onset": 2,
        "spelling": 0,
        "predicted": 3,
        "reference": 2,
    }
    assert result["by_part"]["B"]["reference"] == 0 and result["bars"] == 1
    assert stages(r, notes, {("A", 1): (2, 2)})["overall"]["duration"] == 0
