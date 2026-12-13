"""Use motif phase across long silences to check for inserted or omitted counts."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Pause:
    start: float
    end: float
    change: float
    support: float
    gain: float


def pause_edits(clock, notes, pairs):
    """Consider each pair of adjacent phrases once. Exclude longer-range links."""
    n, d = clock.meters[0]
    width = 4 * n / d
    starts = notes[:, 0]
    at = clock.position(starts)
    silence = starts[1:] - np.maximum.accumulate(notes[:-1, 1])
    eligible = (np.diff(at) >= 0.75 * width) & (silence > 0.20) & (at[:-1] > 0)
    cuts = np.flatnonzero(eligible)
    if not len(cuts) or not len(pairs):
        return ()
    boundaries = 0.5 * (starts[cuts] + starts[cuts + 1])
    left, right, weights = pairs.T
    i, j = np.searchsorted(boundaries, [left, right])
    # Each matching pair votes for the same bar position after a pause.
    # Limit the adjustment to one count, well below a full bar.
    step = min(1.0, 4 / d)
    choices = np.array([0.0, -step, step])
    delta = clock.position(right) - clock.position(left)
    votes = np.cos(2 * np.pi * (delta[:, None] + choices) / width)
    eligible = j == i + 1
    vote = np.zeros((len(cuts), len(choices)))
    np.add.at(vote, i[eligible], (votes * weights[:, None])[eligible])
    count = np.bincount(i[eligible], weights=weights[eligible], minlength=len(cuts))
    edits = []
    for k, index in enumerate(cuts):
        if count[k] < 8:
            continue
        score = vote[k] / count[k]
        pick = score.argmax()
        improvement = score[pick] - score[0]
        if (
            improvement > 0.30
            and score[pick] > 0.30
            and score[pick] - np.partition(score, -2)[-2] > 0.15
        ):
            edits.append(
                Pause(
                    float(at[index]),
                    float(at[index + 1]),
                    float(choices[pick]),
                    float(count[k]),
                    float(improvement),
                )
            )
    return tuple(edits)


def repair(clock, edits):
    """Stretch only the marked gaps. No event moves in physical time."""
    if not edits:
        return clock
    n, d = clock.meters[0]
    width = 4 * n / d
    x = np.array([v for p in edits for v in (p.start, p.end)])
    step = np.cumsum([v for p in edits for v in (0, p.change)])
    q = np.unique(np.r_[clock.quarters, x])
    t = clock.time(q)
    q = q + np.interp(q, x, step)
    count = int(np.ceil(q[-1] / width))
    bars = np.arange(count + 1) * width
    if bars[-1] > q[-1]:
        t = np.r_[t, t[-1] + (bars[-1] - q[-1]) * (t[-1] - t[-2]) / (q[-1] - q[-2])]
        q = np.r_[q, bars[-1]]
    return replace(
        clock,
        times=t,
        quarters=q,
        bars=bars,
        meters=((n, d),) * count,
        source=clock.source + "/pause",
    )
