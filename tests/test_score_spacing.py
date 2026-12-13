"""Page reflow must leave the entire notation and the role labels byte-identical."""

import pytest

from scripts.score_spacing import alternatives
from symphony.engraving.lily import source
from symphony.engraving.rhythm import Layout
from tests.test_symphony_score import example


def test_a3_resizes_touch_only_paper_commands():
    text = source(Layout(example()), title="Test", subtitle="Rehearsal", composer="Musician")
    preamble, notes = text.split("\\header {", 1)
    versions = dict(alternatives(text))
    assert "margins" in versions and "staff-0.98" in versions
    for name, value in versions.items():
        new, post = value.split("\\header {", 1)
        assert notes == post and preamble != new
        if name == "margins":
            assert "top-margin = 14" in new and "bottom-margin = 15" in new
            assert "staff-size" in new
    with pytest.raises(ValueError):
        list(alternatives(text.replace('"a3"', '"a4"')))
    with pytest.raises(ValueError):
        list(alternatives(preamble))
