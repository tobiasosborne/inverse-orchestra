"""One-note counterfactuals with nonoverlapping test intervals."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from orchestra.parts import PARTS

from .loss import DEFAULT, Scene, Settings
from .tone import RATE, fit_players

CONTROLS = {
    "joint": DEFAULT,
    "spectral": Settings(0.0),
    "signed": Settings(1.0),
    "fixed": Settings(fitted_phase=False),
    "generic": DEFAULT,
    "wrong": DEFAULT,
    "shift": DEFAULT,
    "alone": DEFAULT,
}


def summarize(y, attacks, players, start, settings=DEFAULT, *, sweeps=2):
    """Render the other sounding notes, refining only their local controls."""
    scene = Scene(y, settings)
    order = [i for i, n in enumerate(attacks) if n.end + 0.20 > start]
    active = {}
    for step in range(sweeps):
        for i in order if not step % 2 else reversed(order):
            n = attacks[i]
            if i in active:
                active[i].rendered.add(scene, -1)
            opt = scene.offer(n, players[n.chair])
            opt.rendered.add(scene, 1)
            active[i] = opt
    return scene, active


def stimulus(y, notes, arm):
    """Fit the same opening, and use only later audio for the timing sham."""
    duration = len(y) / RATE
    start = duration * 0.5
    players = fit_players(y, notes, duration * 0.35)
    if arm == "generic":
        players = players.generic()
    if arm == "wrong":
        players = players.permuted()
    if arm == "shift":
        y = y.copy()
        j = round((start - 0.2) * RATE)
        y[j:] = np.roll(y[j:], round(0.381966 * (len(y) - j)))
    return y, players, start


@dataclass(frozen=True)
class Probe:
    index: int
    notes: tuple
    # The answer key is used only after all counterfactuals have been scored.
    roles: tuple


def design(notes, duration, seed):
    """Challenge genuine attacks and pitch-matched empty slots separately.

    Choose nonoverlapping sounding intervals so removing one test note
    cannot expose another test note at the same time. Avoid same-pitch
    doublings, for which a second physical attack can still be audible.
    """
    random = np.random.default_rng(seed)
    t = np.array([(e.start, e.end, e.pitch) for e in notes])
    chairs = sorted({n.chair for n in notes})
    selected = []
    for j in random.permutation(len(notes)):
        n = notes[j]
        if n.start < duration * 0.5 or n.end > duration - 0.1 or n.end - n.start < 0.125:
            continue
        overlap = (t[:, 0] < n.end + 0.10) & (t[:, 1] > n.start - 0.10)
        overlap[j] = False
        if any(overlap[z.index] for z in selected) or np.any(overlap & (t[:, 2] == n.pitch)):
            continue
        cases = {"positive": n}
        for key, deltas in (("near", (-1, 1)), ("octave", (-12, 12))):
            for delta in random.permutation(deltas):
                pitch = n.pitch + int(delta)
                part = PARTS[n.chair.section]
                if part.low <= pitch <= part.high and not np.any(overlap & (t[:, 2] == pitch)):
                    cases[key] = replace(n, pitch=pitch)
                    break
        for k in random.permutation(len(chairs)):
            chair = chairs[k]
            if chair.section != n.chair.section and chair.part.low <= n.pitch <= chair.part.high:
                cases["section"] = replace(n, chair=chair)
                break
        if len(cases) > 1:
            roles = tuple(str(v) for v in random.permutation(list(cases)))
            selected.append(Probe(int(j), tuple(cases[r] for r in roles), roles))
    return sorted(selected, key=lambda p: p.index)


def compare(y, notes, probes, arm):
    """No roles, labels or alternative scores enter the waveform scorer."""
    signal, players, start = stimulus(y, notes, arm)
    removed = {p.index for p in probes}
    context = tuple(n for i, n in enumerate(notes) if i not in removed)
    scene, _ = summarize(
        signal, context, players, start, CONTROLS[arm], sweeps=0 if arm == "alone" else 2
    )
    return [[scene.offer(n, players[n.chair]).record() for n in p.notes] for p in probes]
