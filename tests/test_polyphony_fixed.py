from dataclasses import replace

import numpy as np
import pytest

from experiments.polyphony.fixed import retime_holds
from experiments.polyphony.select import Proposals
from symphony.score import Attack, Chair


def test_retime_only_holds_and_share_a_matched_onset_across_doublings():
    first = Attack(0.98, 1.48, 66, Chair(8), 81, 0.7, 0.5, 59)
    same = replace(first, chair=Chair(8, 2))
    wind = replace(first, chair=Chair(0))
    near = replace(first, start=1.03, end=1.5)
    extra = replace(first, chair=Chair(16))
    unrelated = replace(first, pitch=67)
    original = (near, first, same, wind, extra, unrelated)
    ends = np.full((1, 12), 1.2)
    ends[0, 8] = 1.4
    ends[0, 0] = 1.1
    # Raw hold .20 s, calibrated onset 1.01 s. The shift should never be
    # transferred to the original onset. Both desk and source IDs survive.
    proposals = Proposals(
        np.array([[1.0, 1.2, 66]]),
        np.ones(1),
        np.zeros((1, 21)),
        np.ones((1, 5), bool),
        np.zeros((1, 12)),
        np.zeros((1, 12)),
        True,
        np.array([1.01]),
        ends + 0.01,
    )
    revised = retime_holds(original, proposals)
    assert len(revised) == len(original)
    assert tuple(replace(a, end=b.end) for a, b in zip(revised, original, strict=True)) == original
    assert [a.end for a in revised] == pytest.approx([1.5, 1.98, 1.98, 1.23, 1.48, 1.48])
    assert retime_holds(original, proposals, tolerance=0.01) == original
    with pytest.raises(ValueError):
        retime_holds(original, proposals, tolerance=-0.1)
    with pytest.raises(ValueError):
        retime_holds(original, replace(proposals, starts=None))
