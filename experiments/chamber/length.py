"""Use repeated articulation in a line to distinguish short values from long gaps."""

from dataclasses import replace

import numpy as np

from experiments.values import _write
from experiments.values.choices import _neighbors
from symphony.score import PPQ


def interpret(score):
    """Return a new score with the same attacks, start ticks and player assignments.

    A single dry release is weak evidence. Repeated clean half-length
    contacts in a regular pattern support a written rest between attacks.
    Near-continuous contacts favor the full interval to the next attack.
    """
    score = replace(score, notes=tuple(sorted(score.notes, key=lambda n: (n.start, n.attack))))
    starts = np.array([note.start for note in score.notes])
    if not len(starts):
        return score
    lengths = np.array([note.stop - note.start for note in score.notes])
    attacks = [a for _, a in score.rows()]
    chairs = np.array([a.chair.code for a in attacks])
    earlier, later, after, _ = _neighbors(score, starts)
    contact = np.array([a.end - a.start for a in attacks])
    duration = score.time(starts + np.maximum(0, later)) - score.time(starts)
    duty = (contact / np.maximum(duration, 0.005)).clip(0.0, 1.3)
    usable = np.isin(later, [6, 8, 12, 16, 18, 24, 36, 48])
    for i in np.flatnonzero(usable):
        interval = later[i]
        # Distinguish an individual rest from the articulation of the phrase.
        lo, hi = np.searchsorted(starts, [starts[i] - 10 * PPQ, starts[i] + 10 * PPQ])
        j = np.arange(lo, hi)
        j = j[(later[j] == interval) & (j != i)]
        neighbors = earlier[i] == interval or after[i] == interval
        cohort = j[chairs[j] == chairs[i]]
        if len(cohort) < 3:
            cohort = j
        if not len(cohort):
            continue
        mid = float(np.median(duty[cohort]))
        if 0.24 < mid < 0.68 and len(cohort) >= 3 and 0.17 < duty[i] < 0.72:
            lengths[i] = interval // 2
        elif (neighbors or len(cohort) >= 3) and mid >= 0.68 and 0.64 <= duty[i]:
            lengths[i] = interval
    return _write(score, starts, lengths)
