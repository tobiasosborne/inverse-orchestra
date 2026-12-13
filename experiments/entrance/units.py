"""Competing note-value scales for a fixed performance-time map."""

import numpy as np


def concentration(x):
    return float(abs(np.mean(np.exp(2j * np.pi * x)))) if len(x) else 0.0


def unit_scores(seed, notes, g, peaks):
    """Continuously compare a quaver pulse to a quarter pulse.

    The default preserves the musician's existing count. A change to
    shorter values needs both subdivision and pulse evidence.
    """
    dt = float(np.median(np.diff(seed.times) / np.diff(seed.quarters)))
    width = float(np.median(np.diff(seed.bars)))
    q = seed.position(notes[:, 0])
    beat, down = (seed.position(t) for t in peaks)
    quarters = concentration(q)
    quavers = concentration(2 * q)
    pulse = max(concentration(beat / 2), concentration(down / width))
    density = len(g.times) / max(np.ptp(q), 1.0)
    holds = np.mean(seed.position(notes[:, 1]) - q > 0.56)
    penalty = 0.75 * max(0.0, np.log2(1.2 / (dt * width)), np.log2(dt / 0.5))
    clarity = min(quarters + 0.2, quavers, pulse)
    short = clarity - penalty - 0.20 * max(0.0, density - 1.60) + 0.05 * holds
    options = {1.0: 0.0, 0.5: float(short - 0.60)}
    measures = {m for m in seed.meters}
    triples = 0.0
    if all(n % 3 == 0 and n >= 6 and d >= 8 for n, d in measures):
        # Three equally spaced subdivisions per dotted beat can also
        # represent a simple pulse with written triplets.
        phases = 2 * (q - seed.pickup)
        grid = np.rint(phases)
        cells = np.unique(grid[abs(phases - grid) < 0.26])
        beats = np.arange(0, seed.quarters[-1] - seed.pickup, 1.5)
        if len(beats):
            full = np.isin(np.arange(len(beats) * 3).reshape(-1, 3), cells)
            triples = float(full.all(axis=1).mean())
            options[2 / 3] = triples - 0.50
    diagnostics = {
        "quarter_lock": quarters,
        "eighth_lock": quavers,
        "pulse_lock": pulse,
        "density": float(density),
        "held_fraction": float(holds),
        "quarter_seconds": dt,
        "tempo_penalty": float(penalty),
        "triples": triples,
    }
    return options, diagnostics
