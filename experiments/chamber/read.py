"""Decode a chamber mixture under shared and take-specific instrument profiles."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from experiments.portfolio.classifier import design, predict
from experiments.sections.detect import play_level
from symphony.score import Attack

from . import profile
from .continuity import link_table, presence
from .doubling import select
from .inventory import VOCABULARY, rank
from .trajectory import balanced, chairs, emission, support, trace

WIDTH = 24
KEEP = 0.35
COPY = 0.35


def _attacks(d, seats, path, real, preferences, accept, extra=None):
    pitch = d["notes"]
    levels = play_level(d["env"])
    probabilities = softmax(preferences, axis=1)
    result = []
    extra = {} if extra is None else extra
    for i in np.flatnonzero(accept):
        a, b, p = pitch[i]
        player = path[i]
        confidence = real[i]
        member = np.array([s.section == seats[player].section for s in seats])
        affinity = float(probabilities[i, member].sum().clip(0, 1))
        velocity = int(levels[min(len(levels) - 1, round(a * 50) + 2)])

        voices = [(player, affinity)]
        if i in extra:
            voices.append(extra[i])
        for k, prob in voices:
            result.append(
                Attack(
                    float(a), float(b), int(p), seats[k], velocity, float(confidence), prob, int(i)
                )
            )
    return tuple(result)


def _costs(d, seats):
    obs = emission(d, seats)
    return 0.60 * obs + 0.40 * balanced(obs)


def _correction(tone, table, exclude=None):
    spectrum, cue = tone.evaluate(table, exclude=exclude)
    return 2 * (spectrum - tone.static) + 10 * cue


@dataclass(frozen=True)
class Reader:
    models: dict
    bank: object
    donor: np.ndarray | None = None
    timbre: np.ndarray | None = None

    def anchor(self, d, seats):
        signal = _costs(d, seats)
        return profile.measure(d, seats, self.bank), trace(d, signal, width=WIDTH)

    def proposals(self, d, seats, *, controls=True):
        """Fit each source from anonymous observations only.

        Calibration, sham and shared arms all keep precisely the same rows.
        The final optional unison test can add a second chair to a row.
        """
        real = expit(self.models["note"].apply(presence(d)))
        accept = real >= KEEP
        links = 0.20 * np.clip(link_table(d, self.models["link"]) + 1.0, -6.0, 6.0)
        line = _costs(d, seats)
        tone, start = self.anchor(d, seats)
        generic = line + 2 * tone.static
        residual = _correction(tone, tone.summaries(start), exclude=start)
        tuned = generic + residual
        if controls:
            native, _, outside = support(d, seats)
            prior = np.log(0.000001 + native) - 6.9 * (outside > 0)
            for name, keep in (("native", np.ones(len(real), bool)), ("independent", accept)):
                yield name, _attacks(d, seats, prior.argmax(1), real, prior, keep)
            yield "trajectory", _attacks(d, seats, start, real, line, accept)
            control = {
                "lines": line,
                "shared": generic,
                "permuted": generic + np.roll(residual, 1, axis=1),
            }
            if self.timbre is not None:
                portfolio = predict(design(d), self.timbre)
                opinion = portfolio[:, [VOCABULARY.index(c.section) for c in seats]]
                control["portfolio"] = tuned + 0.16 * np.log(opinion + 0.005)
            if self.donor is not None:
                donor = self.donor[:, [VOCABULARY.index(c.section) for c in seats]]
                # A line without an unrelated model gets no relative adjustment.
                known = donor[:, :, 0].sum(axis=0) > 0
                offset = _correction(tone, donor)
                if known.any():
                    offset[:, known] -= offset[:, known].mean(axis=1, keepdims=True)
                offset[:, ~known] = 0.0
                control["other"] = generic + offset
            # Calibration from the opening only. The prefix Viterbi path is
            # computed independently to keep later assignments out of the fit.
            boundary = 0.35 * len(d["env"]) / 50
            n = int(np.searchsorted(d["notes"][:, 0], boundary))
            if n:
                prefix = {key: d[key][:n] for key in ("notes", "votes", "emb", "observed")}
                prefix["names"] = d["names"]
                initial = trace(prefix, _costs(prefix, seats), width=WIDTH)
                delta = _correction(tone, tone.summaries(initial))
                delta[tone.times < boundary + 1.5] = 0
            else:
                delta = 0.0
            control["opening"] = generic + delta
            for name, base in control.items():
                path = trace(d, base, width=WIDTH, links=links)
                yield name, _attacks(d, seats, path, real, base, accept)
        path = trace(d, tuned, width=WIDTH, links=links)
        yield "adapted", _attacks(d, seats, path, real, tuned, accept)
        if "second" in self.models:
            extra = select(d, seats, path, accept, self.models["second"], COPY)
            yield "unisons", _attacks(d, seats, path, real, tuned, accept, extra)

    def anonymous(self, d, *, use_portfolio=True):
        """Audio only, with the twelve-family vocabulary and no roster."""
        prior = (
            predict(design(d), self.timbre) if use_portfolio and self.timbre is not None else None
        )
        choices = rank(d, portfolio=prior)
        seats = chairs(choices[0][0])
        events = dict(self.proposals(d, seats, controls=False))
        return events.get("unisons", events["adapted"]), choices
