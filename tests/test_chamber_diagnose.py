from fractions import Fraction

from scripts.chamber_diagnose import counts, fit_grid


def test_disjoint_scale_and_origin_in_diagnostic_only():
    pairs = [(Fraction(i, 2), Fraction(i, 4) - 2) for i in range(24)]
    assert fit_grid(pairs) == (Fraction(1, 2), -2)
    assert fit_grid([]) == (1, 0)


def test_diagnostic_levels_preserve_pitch_identity_and_unison_count():
    notes = [
        (64, 8, 2, (4, 4), Fraction(1), Fraction(9), Fraction(1, 2), Fraction(1), Fraction(0))
    ] * 2
    alternative = [
        (64, 8, 2, (2, 2), Fraction(1), Fraction(9), Fraction(1, 2), Fraction(1), Fraction(0))
    ]
    a, b = counts(notes), counts(alternative)
    assert not (a["strict_span"] & b["strict_span"])
    assert (a["same_bar_span"] & b["same_bar_span"]).total() == 1
    assert a["shifted_span"].total() == 2
