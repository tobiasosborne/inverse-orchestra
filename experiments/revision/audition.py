"""Measure equal-budget score alternatives on a shared synthesized background."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .challenge import summarize
from .loss import DEFAULT, Scene, oscillator
from .tone import RATE


@dataclass(frozen=True)
class Controls:
    gain: float
    phase: float
    cents: float


@dataclass(frozen=True)
class Audition:
    # Costs are relative to the energy of the same target interval.
    # A positive change denotes a reduction in residual energy.
    before_gain: float
    after_gain: float
    improvement: float
    wave: float
    power: float
    coherence: float
    energy: float
    controls: tuple[Controls, ...]

    def as_dict(self):
        return asdict(self)


def controls(render):
    return Controls(render.gain, render.phase, render.cents)


def render(notes, parameters, players, frames):
    """Synthesize the tested notes from the compact controls alone."""
    y = np.zeros(frames, np.float32)
    for n, state in zip(notes, parameters, strict=True):
        if state is None:
            continue
        start, z = oscillator(n, players[n.chair], state.cents, frames)
        tone = z.real * np.float32(np.cos(state.phase)) + z.imag * np.float32(np.sin(state.phase))
        y[start : start + len(tone)] += np.float32(state.gain) * tone
    return y


def energy(scene, r):
    return max(
        1e-12, float(np.sum(scene.target[r.start : r.start + len(r.waveform)] ** 2, dtype=float))
    )


def increment(scene, r):
    """Change in the sample and power objectives from adding one rendering."""
    sl = slice(r.start, r.start + len(r.waveform))
    v = scene.target[sl] - scene.rendered[sl]
    y = np.float32(r.gain) * r.waveform
    time = float(np.sum((v - y) ** 2 - v**2, dtype=float))
    sq = np.array([r.gain**2], np.float32)
    spectral = np.mean(
        [view.change(p, sq)[0] for view, p in zip(scene.spectra, r.patches, strict=True)]
    )
    return np.array([time, float(spectral)])


def candidate(scene, players, notes, renderings=None):
    """Each candidate gets the same gain, phase and tuning search per note.

    In a two-part exchange the second note sees the first one on both
    sides. Undo the whole trial before evaluating the rival.
    """
    used = []
    changes = np.zeros(2)
    coherent = []
    for i, n in enumerate(notes):
        r = scene.offer(n, players[n.chair]).rendered if renderings is None else renderings[i]
        change = increment(scene, r)
        changes += change
        size = r.gain**2 * float(np.dot(r.waveform, r.waveform))
        # Recover squared residual projection along the selected signed
        # atom from the change in squared error and its energy.
        dot = 0.5 * (size - change[0])
        coherent.append(max(0.0, dot) ** 2 / max(1e-25, size * energy(scene, r)))
        used.append(r)
        r.add(scene, 1)
    for r in reversed(used):
        r.add(scene, -1)
    return changes, tuple(controls(r) for r in used), min(coherent, default=0.0)


def audition(scene, players, notes, active, edit, *, isolated=None):
    """Compare two discrete hypotheses while protecting the original mix."""
    old = tuple(notes[i] for i in edit.indices)
    original = tuple(active[i].rendered for i in edit.indices)
    for r in original:
        r.add(scene, -1)
    trial = scene if isolated is None else isolated
    start, stop = edit.span(notes)
    sl = slice(round(start * RATE), round((stop + 0.055) * RATE))
    ref = max(1e-12, float(np.sum(scene.target[sl] ** 2, dtype=float)))
    old_cost, _, old_coherence = candidate(trial, players, old)
    new_cost, settings, new_coherence = candidate(trial, players, edit.notes)
    weight = scene.settings.signed_weight
    coeff = np.array([weight, 1 - weight])
    # Reconsidering the old note is free. Do not credit a proposal for a
    # better local rendering of an unchanged hypothesis.
    if isolated is None:
        prior_cost, _, prior_coherence = candidate(scene, players, old, original)
        if prior_cost @ coeff < old_cost @ coeff:
            old_cost, old_coherence = prior_cost, prior_coherence
    for r in original:
        r.add(scene, 1)
    change = (old_cost - new_cost) / ref
    return Audition(
        -float(old_cost @ coeff) / ref,
        -float(new_cost @ coeff) / ref,
        float(change @ coeff),
        float(change[0]),
        float(change[1]),
        float(new_coherence if edit.notes else old_coherence),
        ref,
        settings,
    )


@dataclass
class Study:
    trials: tuple[Audition, ...]
    parameters: tuple[Controls | None, ...]
    settings: object


def score_edits(y, attacks, players, edits, settings=DEFAULT, *, alone=False):
    start = 0.5 * len(y) / RATE
    scene, active = summarize(y, attacks, players, start, settings)
    isolated = Scene(scene.target, settings) if alone else None
    trials = tuple(audition(scene, players, attacks, active, e, isolated=isolated) for e in edits)
    params = tuple(
        controls(active[j].rendered) if j in active else None for j in range(len(attacks))
    )
    return Study(trials, params, settings)
