"""Use every clock segment for playback and fewer marks on the page."""

from bisect import bisect_right
from itertools import pairwise

from symphony.score import PPQ


def tempos(clock):
    for (start, a), (stop, b) in pairwise(clock):
        yield start, (b - a) * PPQ / (stop - start)


def bars_with_tempo(score):
    events = [[] for _ in score.bars]
    i = 0
    for start, seconds_per_quarter in tempos(score.clock):
        while score.bars[i].stop <= start:
            i += 1
        events[i].append((start - score.bars[i].start, 60 / seconds_per_quarter))
    return events


def visible_tempos(score):
    """Mark the initial tempo and sustained changes of at least roughly one fifth."""
    ticks = [tick for tick, _ in score.clock]
    seconds = [seconds for _, seconds in score.clock]

    def time(tick):
        if tick == ticks[-1]:
            return seconds[-1]
        i = bisect_right(ticks, tick) - 1
        fraction = (tick - ticks[i]) / (ticks[i + 1] - ticks[i])
        return seconds[i] + fraction * (seconds[i + 1] - seconds[i])

    rates = [
        60 * (bar.stop - bar.start) / (PPQ * (time(bar.stop) - time(bar.start)))
        for bar in score.bars
    ]
    first = 1 if score.bars[0].short and len(rates) > 1 else 0
    shown = rates[first]
    marks = {0: max(1, round(shown))}
    for i in range(first + 1, len(rates) - 1):
        rate = (rates[i] + rates[i + 1]) / 2
        if abs(rate - shown) >= 0.18 * shown and abs(rates[i] - rates[i + 1]) <= 0.12 * rate:
            shown = rate
            marks[i] = max(1, round(shown))
    return marks


def rehearsal_marks(layout, interval):
    if not interval:
        return {}
    return {
        i: str(layout.number(i))
        for i in range(len(layout.score.bars))
        if layout.number(i) > 1 and (layout.number(i) - 1) % interval == 0
    }
