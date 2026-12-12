"""Combine independent readings while staying on the quartet's writable grids."""

import numpy as np

from experiments.conductor import alternatives
from experiments.quartet.accents import structure
from experiments.quartet.clock import attacks, features
from experiments.quartet.council import relative


def readings(d, decoder, ranker):
    """The specialist supplies writable paths. The free pulse reader can support them."""
    paths, raw = features(d)
    terms = relative(np.column_stack([raw, structure(d, paths)]))
    original = decoder.original.ranker.scores(raw)
    accents = (
        original
        + decoder.extended.scores(terms)
        + 0.5 * (decoder.choice.scores(raw) + decoder.extra_choice.scores(terms))
    ) / 2
    idx = attacks(d)
    events = np.column_stack([d["meta"][idx, :3], np.zeros(len(idx))])
    clocks = alternatives(d, events, limit=12, model=ranker)
    return paths, original, accents, clocks


def support(paths, clocks):
    """Measure agreement on bar phase and count, unit and within-bar time."""
    row = []
    for p in paths:
        candidates = []
        time = p.time(np.linspace(0, p.length, p.bars + 1))
        period = p.length / ((time[-1] - time[0]) * p.bar)
        for c in clocks:
            if len(c.meters) != p.bars:
                continue
            weight = np.exp(0.9 * (c.score - clocks[0].score))
            elastic = np.exp(-np.mean(abs(time - c.time(c.bars))) * period * 6.0)
            rate = np.exp(-3 * abs(np.log2(c.bars[-1] / p.length)))
            exact = float(c.meters[0] == p.meter)
            candidates.append(weight * (0.3 + 0.7 * elastic) * (0.12 + 0.46 * rate + 0.42 * exact))
        row.append(max(candidates, default=0.0))
    return np.array(row)


def select(paths, original, accents, support, blend=0.55, bonus=2.0):
    scores = (1 - blend) * original + blend * accents + bonus * support
    return paths[scores.argmax()]
