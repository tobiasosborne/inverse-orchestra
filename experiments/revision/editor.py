"""Conservative note edits with shared timing and an auditable residual objective."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from experiments.conductor import Clock
from symphony.chamber import write_attacks
from symphony.score import PPQ, Score

from .audition import Study, render, score_edits
from .candidates import Edit, generate
from .loss import DEFAULT
from .tone import RATE, Players, fit_players, mono


@dataclass(frozen=True)
class Policy:
    add: float = 0.048
    drop: float = 0.005
    pitch: float = 0.048
    section: float = 0.025
    coherent: float = 0.006
    strict: bool = False
    veto: bool = True


DEFAULT_POLICY = Policy()
GAP = 0.20


def eligible(notes, edit, trial, policy):
    """Keep ambiguous parts, coincident upper partials and busy lines intact."""
    if policy.strict and min(trial.wave, trial.power) <= 0:
        return False
    gain = trial.improvement
    if edit.kind == "drop":
        if gain <= -policy.drop:
            return False
        return not policy.veto or (
            notes[edit.indices[0]].confidence < 0.7
            and trial.coherence < 0.001
            and (edit.harmonic or edit.occupancy > 0.4 or edit.support < 2)
        )
    if edit.kind == "add":
        if gain < policy.add:
            return False
        return not policy.veto or (
            trial.coherence >= policy.coherent
            and (edit.support >= 2 or edit.repairs >= 1)
            and edit.occupancy <= 0.35
            and (not edit.harmonic or edit.repairs >= 2)
        )
    if edit.kind == "pitch":
        if gain < policy.pitch:
            return False
        return not policy.veto or (
            trial.coherence >= policy.coherent and not edit.harmonic and trial.before_gain < 0.02
        )
    if gain < policy.section:
        return False
    return not policy.veto or (
        edit.support >= (3 if edit.kind == "swap" else 2)
        and edit.prior >= -0.35
        and edit.articulation >= -0.45
        and edit.occupancy <= 0.2
    )


def independent(a, b):
    # The longest Fourier window lasts 128 ms and release tails last 55 ms.
    return a[1] + GAP <= b[0] or b[1] + GAP <= a[0]


def choose(notes, edits, study, policy=DEFAULT_POLICY, kinds=None):
    """Take the largest independent improving edits first.

    There is a per-attack cost of policy.drop times the local signal energy.
    Sharing a time window would require rescoring the other edit. Instead
    require disjoint waveform and STFT support for this round.
    """
    ranked = []
    for i, (e, s) in enumerate(zip(edits, study.trials, strict=True)):
        if kinds is not None and e.kind not in kinds:
            continue
        if eligible(notes, e, s, policy):
            priority = s.improvement + policy.drop * (len(e.indices) - len(e.notes))
            ranked.append((priority, i))
    selected = []
    spans = []
    for _, i in sorted(ranked, key=lambda row: (-row[0], row[1])):
        window = edits[i].span(notes)
        if all(independent(window, w) for w in spans):
            selected.append(i)
            spans.append(window)
    return tuple(sorted(selected))


def changes(notes, edits, study, selected):
    """Return original attack indices for every retained event."""
    remove = set()
    additions = []
    for i in selected:
        edit = edits[i]
        if remove.intersection(edit.indices):
            raise ValueError("An attack was edited twice")
        remove.update(edit.indices)
        for n, p in zip(edit.notes, study.trials[i].controls, strict=True):
            additions.append((n, p, None))
    retained = [
        (n, p, i)
        for i, (n, p) in enumerate(zip(notes, study.parameters, strict=True))
        if i not in remove
    ]
    group = sorted(retained + additions, key=lambda row: row[0].start)
    if not group:
        raise ValueError("No attacks remain")
    return tuple(zip(*group, strict=True))


def score_clock(score):
    times = np.asarray(score.clock, float)
    bars = np.array([b.start for b in score.bars] + [score.bars[-1].stop]) / PPQ
    meters = tuple(b.meter for b in score.bars)
    pickup = float(bars[1]) if score.bars[0].short else 0.0
    return Clock(times[:, 1], times[:, 0] / PPQ, bars, meters, pickup, source="original-ledger")


def write(score, events, clock):
    """Use the original chamber placement and duration rules on the unchanged clock."""
    if events == score.attacks:
        return score
    updated, _ = write_attacks(events, clock or score_clock(score))
    if updated.clock != score.clock or [b.meter for b in updated.bars] != [
        b.meter for b in score.bars
    ]:
        raise ValueError("Score timing changed")
    return updated


@dataclass(frozen=True)
class Revision:
    original: Score
    score: Score
    players: Players
    proposals: tuple[Edit, ...]
    study: Study
    selected: tuple[int, ...]
    samples: int

    def audition(self):
        """Reproduce the two local fits without passing the recording again."""
        rows, updated, _ = changes(self.original.attacks, self.proposals, self.study, self.selected)
        before = render(self.original.attacks, self.study.parameters, self.players, self.samples)
        after = render(rows, updated, self.players, self.samples)
        return before, after


def revise(score, y, evidence=None, *, clock=None, policy=None, settings=None):
    y = mono(y)
    d = dict(evidence or {}, seconds=len(y) / RATE)
    players = fit_players(y, score.attacks, len(y) / RATE * 0.35)
    edits = generate(score, d)
    study = score_edits(y, score.attacks, players, edits, settings or DEFAULT)
    selected = choose(score.attacks, edits, study, policy or DEFAULT_POLICY)
    rows, _, _ = changes(score.attacks, edits, study, selected)
    return Revision(score, write(score, rows, clock), players, edits, study, selected, len(y))
