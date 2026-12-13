"""Propagate uncertain section activity along a line and across related phrases."""

from dataclasses import dataclass

import numpy as np
from scipy.special import logit

from orchestra.parts import NTRAIN, PARTS

BOUND = np.array([(v.low, v.high) for v in PARTS[:NTRAIN]])
LOCAL = ("bias", "log_odds", "support", "mass", "rival", "register", "extreme", "log_length")
LINES = ("previous", "following", "path_both", "line_share", "repeated_pitch", "other_onset")
ECHO = ("echo", "echo_support", "same_pitch", "same_pitch_support", "accompaniment", "distant")
GROUPS = {
    "local": LOCAL,
    "line": LOCAL + LINES,
    "echo": LOCAL + ECHO,
    "both": LOCAL + LINES + ECHO,
    "no_motif": LOCAL + LINES + ECHO[4:],
    "no_path": LOCAL + LINES[3:] + ECHO,
}


def odds(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


@dataclass(frozen=True)
class Track:
    notes: np.ndarray
    support: np.ndarray
    scores: np.ndarray

    def __post_init__(self):
        n = len(self.notes)
        if (
            not 0 < n <= 2048
            or self.notes.shape != (n, 3)
            or self.scores.shape != (n, NTRAIN)
            or self.support.shape != (n,)
            or not np.isfinite(self.notes).all()
            or np.any(self.notes[:, 1] <= self.notes[:, 0])
            or np.any(self.notes[:, 2] != self.notes[:, 2].round())
            or not np.all((0 <= self.notes[:, 2]) & (self.notes[:, 2] <= 127))
            or not np.all((0 <= self.scores) & (self.scores <= 1))
            or not np.all((0 <= self.support) & (self.support <= 1))
        ):
            raise ValueError("Expected finite probabilities and a short pitched excerpt")

    @property
    def in_range(self):
        p = self.notes[:, 2, None]
        return (p >= BOUND[:, 0]) & (p <= BOUND[:, 1])

    @property
    def allowed(self):
        return self.in_range & (self.scores > 0) & (self.scores < 1)


def trace(edges, evidence):
    """Score the best continuation through up to four strictly ordered attacks."""
    n = len(edges)
    i, j = np.nonzero(edges)
    values = np.zeros_like(evidence)
    for _ in range(4):
        # A long phrase can strengthen a candidate, but a short answer is legal too.
        extended = evidence * (0.55 + 0.45 * np.sqrt(values))
        values = np.zeros_like(evidence)
        np.maximum.at(values, i, edges[i, j, None] * extended[j])
    return values.reshape(n, -1)


def context(dt, dp, weight):
    """A relative-pitch fingerprint of *other* attacks within 1.8 s of each onset.

    Use soft windows in log time, separately before and after the query.
    Exclude the chord itself. No section scores enter the fingerprint.
    """
    i, j = np.nonzero((abs(dt) > 0.065) & (abs(dt) <= 1.8) & (abs(dp) <= 18))
    offset = np.log2(abs(dt[i, j]) / 0.08) / 0.8
    register = (dp[i, j] + 18).astype(int) + 37 * (dt[i, j] > 0)
    out = np.zeros((len(dt), 74, 7), dtype=np.float32)
    for index in (np.floor(offset).astype(int), np.floor(offset).astype(int) + 1):
        contribution = weight[j] * (1 - abs(offset - index))
        np.add.at(out, (i, register, index.clip(0, 6)), contribution)
    out = out.reshape(len(dt), -1)
    return out / np.sqrt(0.7 + np.square(out).sum(1, keepdims=True))


def features(track: Track):
    """Return one recording's features per (attack, candidate section)."""
    t, end, pitch = track.notes.astype(float).T
    p = track.scores.astype(float)
    reliable = p * track.in_range
    support = track.support[:, None]
    mass = p.sum(axis=1, keepdims=True)
    top = np.partition(p, -2, axis=1)[:, -2:]
    rival = np.where(p == top[:, 1, None], top[:, 0, None], top[:, 1, None])
    register = (pitch[:, None] - BOUND[:, 0]) / (BOUND[:, 1] - BOUND[:, 0])
    local = [
        np.ones_like(p),
        odds(p),
        support,
        mass,
        rival,
        register,
        abs(register - 0.5),
        np.log(np.maximum(0.03, end - t))[:, None],
    ]

    dt = t[None, :] - t[:, None]
    dp = pitch[None, :] - pitch[:, None]
    gap = t[None, :] - end[:, None]
    # Permit staccato and prefer small leaps. Penalize two sounding pitches
    # that overlap too much to be a succession within a single line.
    link = np.exp(-0.2 * abs(dt) - 0.19 * abs(dp) - np.maximum(2.4 * gap, -7.0 * gap))
    link *= (dt > 0.067) & (dt <= 2.2) & (abs(dp) <= 16)
    previous = trace(link.T, reliable)
    following = trace(link, reliable)

    def share(graph):
        return (graph @ reliable) / (0.25 + graph @ support)

    repeat = np.exp(-abs(dt) / 2.0) * (dp == 0) * (abs(dt) > 0.067)
    chord = (abs(dt) <= 0.067) & (dp != 0)
    motion = [
        previous,
        following,
        np.sqrt(previous * following),
        share(link + link.T),
        share(repeat),
        share(chord),
    ]

    fingerprint = context(dt, dp, track.support)
    resemblance = (fingerprint @ fingerprint.T).clip(0, 1) ** 4
    far = abs(dt) > 2.2
    resemblance *= far & (abs(dp) <= 12)
    identical = resemblance * (dp == 0)
    # A recurrent part combination can give a weak member evidence when a
    # louder member is heard alone. Compare section vectors on distant notes.
    mix = reliable / np.sqrt(0.04 + np.square(reliable).sum(axis=1, keepdims=True))
    combination = (mix @ mix.T) ** 2 * far
    echo = [
        share(resemblance),
        resemblance @ support,
        share(identical),
        identical @ support,
        share(combination),
        share(far * (abs(dp) <= 5)),
    ]
    keys = LOCAL + LINES + ECHO
    return dict(zip(keys, np.broadcast_arrays(*local, *motion, *echo), strict=True))
