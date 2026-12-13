"""Editorial spelling proposals. They are separate from the immutable score ledger."""

import numpy as np

from symphony.engraving.pitch import NATURALS, STEPS, spell_concert
from symphony.score import PPQ

from .evidence import unit

# The coordinates of C, D, E, F, G, A and B on the line of fifths.
LETTER = np.array([0, 2, 4, -1, 1, 3, 5])


def candidates():
    result = np.full((12, 3, 3), 0, int)
    result[:, :, 0] = -1
    for pc in range(12):
        possibilities = [
            (k, alter, int(LETTER[k] + 7 * alter))
            for k, base in enumerate(NATURALS)
            for alter in range(-2, 3)
            if (base + alter) % 12 == pc
        ]
        result[pc, : len(possibilities)] = sorted(possibilities, key=lambda item: item[2])
    return result.transpose(2, 0, 1)


STEP, ALTER, POSITION = candidates()
STANDARD = np.array(
    [
        [
            [STEPS.index(spell_concert(p, k, m)[0]) for p in range(60, 72)]
            for m in ("major", "minor")
        ]
        for k in range(-7, 8)
    ]
)


def local_context(data):
    """Observe chord, local melody and chromatic motion, relative to each pitch."""
    start, stop, pitch, staff, _, confidence = data.notes.T
    pc = pitch.astype(int) % 12
    order = np.argsort(start, kind="stable")
    t = start[order]
    mass = np.sqrt(np.clip((stop - start) / PPQ, 0.12, 2) * np.clip(confidence, 0.04, 1))
    hist = (np.eye(12)[pc] * mass[:, None])[order]
    integral = np.vstack([np.zeros(12), np.cumsum(hist, axis=0)])
    relative = (np.arange(12)[None, :] + pc[:, None]) % 12
    features = []
    for width in (0.05, 1.0, 4.0, 14.0):
        a, b = np.searchsorted(t, start + np.array([[-width], [width]]) * PPQ)
        window = integral[b] - integral[a]
        features.append(unit(np.take_along_axis(window, relative, axis=1)))
    line = np.lexsort((pitch, start, staff))
    for shift in (-1, 1):
        nbr = np.empty(len(line), int)
        nbr[line] = np.roll(line, shift)
        delta = pitch[nbr] - pitch
        valid = (
            (staff[nbr] == staff)
            & ((start - start[nbr]) * shift > 0)
            & (abs(start[nbr] - start) <= 3 * PPQ)
        )
        features.append((delta[:, None] == np.arange(-6, 7)[None, :]) * valid[:, None])
    return np.column_stack(features)


def constraints(pc, key, mode):
    """Independent terms for the alternative spellings of a single pitch."""
    step = STEP[pc]
    alt = ALTER[pc]
    q = POSITION[pc]
    # The seven signature members occupy [k-1, k+5].
    dist = q - key[:, None] - 2
    standard = STANDARD[key + 7, mode, pc][:, None]
    return np.stack(
        [
            abs(dist),
            abs(dist) > 3,
            abs(dist) > 5,
            abs(alt),
            abs(alt) == 2,
            alt,
            step == standard,
            (alt == 0) & (abs(dist) > 3),
            (alt * key[:, None] < 0),
        ],
        axis=-1,
    ).astype(float)


def design(data, key, mode):
    bar = np.searchsorted(data.edges, data.notes[:, 0], side="right") - 1
    pc = data.notes[:, 2].astype(int) % 12
    context = local_context(data)
    base = constraints(pc, key[bar], mode[bar])
    # A pitch that forms a third under one spelling can become an
    # augmented second under the other. Compare all neighboring names
    # to the alternatives for this note under the current signature.
    partner = (pc[:, None] + np.arange(12)) % 12
    letter = STANDARD[key[bar, None] + 7, mode[bar, None], partner]
    alt = (partner - np.array(NATURALS)[letter] + 6) % 12 - 6
    partner_pc = LETTER[letter] + 7 * alt
    delta = abs(POSITION[pc, :, None] - partner_pc[:, None, :])
    # Separate simultaneous harmony from the broader tonal surroundings.
    weights = context[:, :48].reshape(-1, 4, 12)
    consonance = np.einsum("nik,njk->nij", np.isin(delta, [1, 3, 4]), weights)
    unusual = np.einsum("nik,njk->nij", delta > 5, weights)
    relative = POSITION[pc] - key[bar, None]
    alterations = relative[:, :, None] == np.array([-5, -4, -3, -2, 6, 7, 8, 9])
    return pc, context, np.concatenate([base, consonance, unusual, alterations], axis=2)


def probabilities(pc, context, base, weights):
    """Each step of twelve fifths moves to an enharmonic equivalent."""
    split = base.shape[-1]
    strength = base @ weights[:split]
    direction = context @ weights[split:]
    strength += direction[:, None] * (POSITION[pc] / 12.0)
    strength[STEP[pc] < 0] = -np.inf
    mass = np.exp(strength - strength.max(axis=1, keepdims=True))
    return mass / mass.sum(axis=1, keepdims=True)


def decode(data, key, mode, weights):
    pc, x, base = design(data, key, mode)
    choice = probabilities(pc, x, base, weights).argmax(axis=1)
    return STEP[pc, choice], ALTER[pc, choice]
