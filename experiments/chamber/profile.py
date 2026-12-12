"""Refine each musician's register and tone without reusing the target phrase."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import softmax

from experiments.resonance.observe import HARMONICS, POWER, unit


@lru_cache(maxsize=4096)
def _prototype(bank, family, pitch):
    """Iowa shapes in the same compressed magnitude units as the microphone."""
    row = np.zeros((3, 2, len(HARMONICS)), np.float32)
    for i, velocity in enumerate((44, 80, 116)):
        for j, phase in enumerate(("attack", "sustain")):
            _, e = bank.template(family, pitch, velocity, phase)
            keep = min(len(HARMONICS), len(e))
            row[i, j, :keep] = e[:keep] ** (POWER / 2)
    return unit(row)


def basis(bank, seats, notes, body):
    """Softly select dynamics, allowing a different level at each candidate event."""
    p = notes[:, 2].astype(int)
    # Interpolate samples in pitch and velocity, then select amplitude on
    # shape alone. A close microphone does not imply a louder player.
    unique, where = np.unique(p, return_inverse=True)
    table = np.array([[_prototype(bank, c.part.name, float(pi)) for c in seats] for pi in unique])[
        where
    ]
    actual = unit(np.column_stack([0.6 * body[:, 68:88], body[:, 48:68], 0.8 * body[:, 88:108]]))
    tone = unit(
        np.concatenate(
            [0.6 * table[:, :, :, 0], table[:, :, :, 1], 0.8 * table[:, :, :, 1]], axis=3
        )
    )
    fit = np.einsum("nkvd,nd->nkv", tone, actual)
    base = unit(np.einsum("nkvd,nkv->nkd", tone, softmax(fit * 22, axis=2)))
    return actual, base


def _match(template, actual):
    return np.einsum("nkd,nd->nk", template, actual)


@dataclass(frozen=True)
class Tone:
    observed: np.ndarray
    expected: np.ndarray
    embedding: np.ndarray
    pitch: np.ndarray
    times: np.ndarray
    confidence: np.ndarray

    @property
    def static(self):
        return _match(self.expected, self.observed)

    def summaries(self, first):
        """One weighted mean per pitch and player, independent of event count and order."""
        n = len(first)
        k = self.expected.shape[1]
        rows = np.column_stack(
            [np.ones(n), self.observed[:n] - self.expected[np.arange(n), first], self.embedding[:n]]
        )
        table = np.zeros((128, k, rows.shape[1]))
        np.add.at(table, (self.pitch[:n], first), rows * self.confidence[:n, None])
        return table

    def evaluate(self, table, *, exclude=None):
        """Shrink toward the shared bank where no reliable neighbors exist.

        The measured correction to the shared instrument and the learned
        embedding use different pitch bandwidths. A take-specific fit
        subtracts contributions from nearby attacks before every query.
        """
        p = self.pitch
        d = self.observed.shape[1]
        delta = p[:, None] - np.arange(128)

        def predict(cols, grain, shrink):
            kernel = np.exp(-0.5 * (delta / grain) ** 2)
            totals = table[:, :, cols]
            pool = (kernel @ totals.reshape(128, -1)).reshape(len(p), table.shape[1], -1)
            mass = kernel @ table[:, :, 0]
            if exclude is not None:
                low = np.searchsorted(self.times, self.times - 1.50, side="right")
                high = np.searchsorted(self.times, self.times + 1.50)
                for i, (lo, hi) in enumerate(zip(low, high, strict=True)):
                    j = np.arange(lo, hi)
                    chairs = exclude[j]
                    w = kernel[i, p[j]] * self.confidence[j]
                    source = (
                        self.embedding[j]
                        if cols.start > d
                        else self.observed[j] - self.expected[j, chairs]
                    )
                    np.add.at(pool[i], chairs, -w[:, None] * source)
                    np.add.at(mass[i], chairs, -w)
            return pool / (shrink + np.maximum(0, mass[:, :, None]))

        body = predict(slice(1, 1 + d), 3.0, 4.0)
        identity = predict(slice(1 + d, None), 6.0, 2.0)
        fitted = unit(np.maximum(0.0, self.expected + body))
        return _match(fitted, self.observed), _match(identity, self.embedding)


def measure(d, seats, bank):
    t, _, pitch = d["notes"].T
    actual, base = basis(bank, seats, d["notes"], d["local"])
    space = unit(np.column_stack((unit(d["emb"].sum(axis=1)), unit(d["hidden"]))))
    confidence = (0.2 + 0.8 * d["meta"][:, 4]) * d["observed"].mean(axis=1)
    return Tone(actual, base, space, pitch.astype(int), t, confidence)
