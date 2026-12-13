"""One independently heard vocal phrase over a fixed orchestral score."""

from dataclasses import replace

import numpy as np

from experiments.sections.detect import play_level

from .placement import _match
from .score import PPQ, Attack, Chair, Score, Written

VOCAL = (12, 13)


def line(events, env):
    """Retain the soloist's measured interval, pitch, confidence and a shared level cue."""
    values = play_level(env)
    previous = 0.0
    result = []
    for i, (start, end, key, confidence) in enumerate(events):
        if not (previous <= start < end and float(key).is_integer() and np.isfinite(confidence)):
            raise ValueError("A soloist requires ordered, non-overlapping pitches")
        a = max(0, min(len(values) - 1, round(float(start) * 50)))
        b = max(a + 1, min(len(values), round(float(end) * 50)))
        velocity = int(np.clip(np.rint(np.median(values[a:b])), 38, 109))
        result.append(
            Attack(
                float(start), float(end), int(key), Chair(12), velocity, float(confidence), 1.0, i
            )
        )
        previous = end
    return tuple(result)


def _place(score, attacks, tolerance):
    grid = np.arange(0, score.bars[-1].stop, 3)
    t = score.time(grid)
    penalty = np.select(
        [grid % PPQ == 0, grid % 12 == 0, grid % 6 == 0], [0.0, 0.007, 0.014], default=0.034
    )
    initial = np.full(len(attacks), -1)
    ranges = []
    for i, event in enumerate(attacks):
        lo, hi = np.searchsorted(t, [event.start - tolerance, event.start + tolerance])
        if lo < hi:
            j = lo + int((abs(t[lo:hi] - event.start) + penalty[lo:hi]).argmin())
            initial[i] = grid[j]
            ranges.append((i, int(lo), int(hi)))
    if not ranges:
        return []
    chosen = sorted(_match(ranges, attacks, grid, t, initial, tolerance))
    # Contiguous sung notes share a boundary. At a longer gap let the
    # singer rest, preferring a simple value near the observed release.
    ends = np.r_[grid, score.bars[-1].stop]
    times = score.time(ends)
    written = []
    for k, (i, on) in enumerate(chosen):
        upper = ends[-1]
        connected = False
        if k + 1 < len(chosen):
            following, upper = chosen[k + 1]
            connected = attacks[following].start - attacks[i].end <= 0.08
        if connected:
            stop = upper
        else:
            a, b = np.searchsorted(ends, [on, upper], side="right")
            choices = ends[a:b]
            values = choices - on
            bias = np.select([values % 12 == 0, values % 6 == 0], [0.0, 0.025], default=0.06)
            lag = abs(times[a:b] - attacks[i].end)
            stop = choices[int((lag + bias).argmin())]
        written.append(Written(i, int(on), int(stop)))
    return written


def replace_singer(score, events, env, *, tolerance=0.135):
    """Return a solo part, full score and exact crosswalk to the original hearing.

    The orchestra retains its timeline, all non-vocal events including
    unplaced ones, and the same written spans. Preserve the old reading
    separately. This proposal is only meaningful for one featured soloist.
    """
    if not np.isfinite(tolerance) or not 0 < tolerance <= 0.5:
        raise ValueError("Unsupported concert placement tolerance")
    singer = line(events, env)
    written = _place(score, singer, tolerance)
    solo = Score(score.bars, score.clock, singer, tuple(written))
    solo.validate_evidence(tolerance)
    kept = [i for i, a in enumerate(score.attacks) if a.part not in VOCAL]
    remap = {k: j for j, k in enumerate(kept)}
    orchestra = tuple(score.attacks[i] for i in kept)
    background = tuple(replace(n, attack=remap[n.attack]) for n in score.notes if n.attack in remap)
    added = tuple(replace(n, attack=n.attack + len(kept)) for n in written)
    full = Score(score.bars, score.clock, orchestra + singer, background + added)
    placed = {n.attack for n in written}
    receipt = {
        "original_orchestral_indices": kept,
        "removed_vocal_indices": [i for i, a in enumerate(score.attacks) if a.part in VOCAL],
        "first_new_index": len(kept),
        "new_attacks": len(singer),
        "written": len(written),
        "unplaced": [i for i in range(len(singer)) if i not in placed],
        "tolerance_seconds": tolerance,
        "level_source": "shared amplitude envelope",
    }
    return solo, full, receipt
