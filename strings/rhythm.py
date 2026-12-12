"""Compare tempo levels, phase and bar groupings over a warped attack grid."""

import itertools

import numpy as np
from scipy.ndimage import median_filter

from orchestra.pulse import FPS, Grid, Q


def cluster(rows, window=0.125):
    events = []
    for n in sorted(rows, key=lambda x: x.a):
        if not events or n.a - events[-1][0].a > window:
            events.append([])
        events[-1].append(n)
    return events


def evidence(beat, times):
    indices = np.rint(np.array(times) * FPS).astype(int)[:, None] + np.arange(-4, 5)
    return beat[:, indices.clip(0, beat.shape[1] - 1)].max(-1).astype(float)


def rhythm(notes, d):
    def anchor(n):
        return getattr(n, "anchor", n.a)

    groups = []
    for n in sorted(notes, key=anchor):
        if not groups or anchor(n) - anchor(groups[-1][0]) > 0.16:
            groups.append([])
        groups[-1].append(n)
    for g, h in itertools.pairwise(groups):
        if len(g) < 2:
            continue
        # If two onsets are very close, align the off-centre player with
        # its nearer neighbours rather than always with the earlier group.
        for n in g[1:].copy():
            if abs(anchor(n) - anchor(h[0])) < min(0.125, abs(anchor(n) - anchor(g[0]))):
                g.remove(n)
                h.append(n)
    times = np.array([np.median([anchor(n) for n in g]) for g in groups])
    if len(times) < 4:
        raise ValueError("Too few distinct attacks")
    gaps = np.diff(times)
    # Estimate the common small subdivision from a robust local pulse.
    seed = float(np.median(gaps))
    near = gaps[(gaps > 0.75 * seed) & (gaps < seed * 1.25)]
    if len(near):
        seed = float(np.median(near))
    ratios = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8])

    def nearest(x):
        return ratios[np.argmin(abs(np.log(x[:, None] / ratios)), axis=1)]

    local = median_filter(gaps / nearest(gaps / seed), size=9, mode="reflect")
    local = 0.7 * local + 0.3 * seed
    from .revisit import meter_cues

    pedals, clock = meter_cues(groups, times, seed, d)
    candidates = []
    # tempo hypotheses all use the same observed onsets. Quarter, eighth
    # and sixteenth notation compete. Strength contrast rejects half-time
    # grids containing uniformly weak beats.
    for factor in (0.5, 1, 1.5, 2, 3, 4):
        period = seed * factor
        if not 0.34 <= period <= 2.1:
            continue
        hops = np.maximum(1, np.rint(gaps / local * 4 / factor)).astype(int)
        ticks = np.r_[0, hops.cumsum()] * 3
        if clock is not None:
            position, _anchors = clock
            # Lock to global beat indices. Local tempo variations must not
            # accumulate into persistent offsets after a grace figure.
            steps = position * 4 / factor
            rounded = np.rint(steps).astype(int) * 3
            if (np.diff(rounded) > 0).all() and np.mean(abs(steps - np.rint(steps))) < 0.22:
                ticks = rounded
        residual = np.mean(np.minimum(1, abs(gaps / (local * factor) - hops / 4) * 4))
        endtime = min(float(d["seconds"]), max(n.b for n in notes))
        tail = max(1, round((endtime - times[-1]) * 4 / (factor * local[-1])))
        end = int(ticks[-1] + tail * 3)
        tq = np.r_[ticks, end]
        secs = np.r_[times, endtime]
        grid = np.arange(0, end, Q // 2)
        observed = np.interp(grid, tq, secs)
        b, down = evidence(d["beat"], observed)
        for phase in (0, Q // 2):
            pick = (grid - phase) % Q == 0
            if pick.sum() < 3:
                continue
            pulse_fit = (
                np.mean(b[pick].clip(-5, 5))
                - 0.34 * np.mean(b[~pick].clip(0, 5))
                - 0.35 * np.std(b[pick].clip(-5, 5))
            )
            onbeat = np.mean(((ticks - phase) % Q) == 0)
            quant = pulse_fit + 1.4 * onbeat - 3.5 * residual - 0.32 * np.log(period / 0.8) ** 2
            # A notation with too many split sixteenths is a last resort.
            quant -= 1.4 * np.mean((ticks - phase) % 6 != 0)
            for meter in (4, 3, 2):
                size = meter * Q
                for pickup in range(phase, size, Q):
                    marked = (grid - pickup) % size == 0
                    if not np.any(marked):
                        continue
                    strong = down[marked].clip(-5, 5)
                    other = down[pick & (~marked)].clip(-5, 5)
                    contrast = strong.mean() - 0.45 * other.mean() if len(other) else strong.mean()
                    prior = {4: 0.6, 3: 0.22, 2: -0.72}[meter]
                    finish = (end - pickup) % size
                    edge = 0.48 if pickup == 0 else -0.22 * pickup / Q
                    edge += 0.75 * (finish == 0) + 0.37 * (end % size == 0)
                    metric = 0.48 * contrast + prior + edge
                    if len(pedals):
                        # A new repeated bass pitch is a structural accent.
                        # Reward even phrase lengths and paired subdivisions.
                        metric += 3.0 * np.mean((ticks[pedals] - pickup) % size == 0)
                        metric += 2.0 * np.mean((ticks[pedals] - pickup) % (2 * size) == 0)
                        metric -= 3.0 * abs(np.log2(factor / 2))
                    elif clock is not None:
                        # Uniformly strong downbeats define a bar even if
                        # that implies a slower written tactus.
                        metric += 0.6 * np.mean(strong) - 0.6 * np.std(strong)
                        metric -= 1.5 * np.mean(other > 2.5) if len(other) else 0
                        metric -= 1.65 * abs(np.log2(factor / 2))
                        if meter == 2 and period > 1.0:
                            metric += 1.2
                    candidates.append(
                        (float(quant + metric), meter, pickup, factor, period, ticks, end)
                    )
    if not candidates:
        raise ValueError("No plausible pulse")
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, meter, pickup, factor, period, ticks, end = candidates[0]
    bar = meter * Q
    if (
        (end - pickup) % bar
        and (end - pickup) % bar <= Q // 2
        and end - (end - pickup) % bar > ticks[-1]
    ):
        end -= (end - pickup) % bar
    length = pickup + max(1, int(np.ceil((end - pickup) / bar))) * bar
    if (
        length - end > 0
        and length - end < Q
        and length - ticks[-1] == Q
        and (endtime - times[-1]) < period * 0.78
    ):
        end = length - Q // 2
    elif length - end < Q // 2:
        end = length
    bars = np.arange(pickup, length + 1, bar)
    if pickup:
        bars = np.r_[0, bars]
    all_ticks = np.arange(0, length + Q, Q)
    times_out = np.interp(
        all_ticks,
        np.r_[ticks, end, length + Q],
        np.r_[times, endtime, endtime + (length + Q - end) * period / Q],
    )
    for g, t in zip(groups, ticks):
        for n in g:
            n.x = int(t)
    info = {
        "meter": meter,
        "meters": [[meter, 4]] * (len(bars) - 1),
        "pickup_ticks": pickup,
        "pulse_seconds": period,
        "fermata": False,
        "fermatas": [],
        "ticks_per_quarter": Q,
        "end_tick": end,
        "time_hypotheses": [
            {
                "score": round(s, 4),
                "quarters": m,
                "pickup": p / Q,
                "seconds_per_quarter": round(f, 4),
            }
            for s, m, p, _, f, *_ in candidates[:10]
        ],
    }
    return Grid(times_out, bars, set()), info, np.r_[ticks, end], np.r_[times, endtime]
