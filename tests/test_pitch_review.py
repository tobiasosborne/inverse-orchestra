from scripts.quartet_review import scale_warning, tuning


def test_tuning_requires_a_large_offset_and_simpler_key():
    assert tuning(7, 6) == 0
    assert tuning(-45, 0) == 0
    assert tuning(-45, 6) == -1
    assert tuning(46, -6) == 1


def test_alternate_pulse_requires_nearby_support():
    first = {"meter": [4, 4], "bars": 8, "score": -1}
    rival = {"meter": [2, 4], "bars": 8, "score": -2}
    assert scale_warning([first, rival]) == 0.5
    assert scale_warning([first, dict(rival, score=-9)]) is None
