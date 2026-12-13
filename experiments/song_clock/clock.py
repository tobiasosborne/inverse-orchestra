"""Write a complete bar map, keeping the singer's first sounding time separate."""

import numpy as np

from experiments.conductor import Clock

from .evidence import FPS


def build(e, path, unit=1.0):
    # A pulse can be a written quarter, half or dotted quarter.
    def signature(count):
        if unit == 1.5:
            return (int(count) * 3, 8)
        return int(count), round(4 / unit)

    times = path.frames / FPS
    if len(times) < 2:
        raise ValueError("Too few detected pulses")
    length = np.median(np.diff(times[-6:]))
    start = np.median(np.diff(times[:5]))
    lead = np.clip(round((times[0] - e.first) / start * 4) / 4, 0, 0.75)
    if times[0] - e.first < 0.28 * start:
        lead = 0.0
    pos = np.arange(len(times)) + lead
    edges = pos[path.phase == 0]
    meters = tuple(signature(m) for m in path.meter[path.phase == 0])
    pickup = lead
    if path.phase[0]:
        pickup += int(path.meter[0] - path.phase[0])
    if pickup:
        meters = (signature(path.meter[0]),) + meters
        edges = np.r_[0.0, edges]
    remaining = path.meter[-1] - path.phase[-1]
    end = times[-1] + remaining * length
    stop = max(end, e.end, e.rows[-1, 0] + 0.12)
    edges = np.r_[edges, pos[-1] + remaining]
    if lead:
        pos = np.r_[0.0, pos]
        times = np.r_[e.first, times]
    return Clock(
        np.r_[times, stop],
        np.r_[pos, edges[-1]] * unit,
        edges * unit,
        meters,
        float(pickup * unit),
        source="song",
    )
