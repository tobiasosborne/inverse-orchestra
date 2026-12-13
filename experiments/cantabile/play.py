"""Compose a single continuous vocal line or a seated, independently breathing choir."""

from pathlib import Path

import numpy as np

from .events import Player
from .oscillator import perform
from .phrase import groups, shape
from .voice import CYCLE, LIMIT, ROLES, VOWELS, Voice, hz

DEFAULT = Path("runs/cantabile/bank/voice.npz")
DIGEST = "ce168a9b956f5c22a0c665b5d38c302d4af989ad555a1abce20ac95e04ea5bdb"


def horizon(lines, seconds, tail):
    if seconds is None:
        seconds = max((n.end_s for line in lines for n in line.tones), default=0.0) + tail
    if not (np.isfinite(seconds) and seconds > 0):
        raise ValueError("Invalid performance length")
    return seconds


class Cantabile:
    def __init__(self, path=DEFAULT, digest=None, *, sample_rate=24000, a4_hz=440):
        if not (
            isinstance(sample_rate, int) and 12000 <= sample_rate <= 96000 and 400 <= a4_hz <= 480
        ):
            raise ValueError("Unsupported sample rate or tuning")
        self.voice = Voice(path, DIGEST if digest is None else digest)
        self.sample_rate = sample_rate
        self.a4_hz = a4_hz

    def template(self, role, pitch, vowel, velocity=78, *, player=None, variant="full"):
        """Return nominal harmonic Hz and unit-sum power, without aspiration or pitch motion."""
        if not (
            role in tuple(ROLES)
            and vowel in tuple(VOWELS)
            and 24 <= pitch <= 96
            and 1 <= velocity <= 127
        ):
            raise ValueError("Expected a single pitched vowel")
        player = player or Player()
        key = pitch + player.detune_cents / 100
        freq = hz(key, self.a4_hz) * CYCLE
        cutoff = min(LIMIT, 0.44 * self.sample_rate)
        keep = freq < cutoff
        db = self.voice.spectrum(
            role, key, vowel, velocity, shift=player.tract_shift, variant=variant
        )
        power = 10 ** ((db + player.tilt_db_octave * np.log2(CYCLE)) / 10)
        power *= (0.5 - 0.5 * np.cos(np.pi * np.clip((cutoff - freq) / (0.1 * cutoff), 0, 1))) ** 2
        return freq[keep], power[keep] / power.sum()

    def phrases(self, line, *, seed=23, player=None, detached=False, chorus=False, variant="full"):
        """One set of dry, low-rate controls per continuous phonation."""
        rng = np.random.default_rng(seed)
        for group in groups(line.tones, rng, detached=detached, chorus=chorus):
            yield shape(
                self.voice,
                line.role,
                group,
                player or Player(),
                rng,
                self.a4_hz,
                chorus=chorus,
                still=variant == "still",
            )

    def solo(
        self,
        line,
        *,
        seconds=None,
        seed=23,
        player=None,
        detached=False,
        variant="full",
        chorus=False,
    ):
        """One dry mono float32 stem on the supplied clock, including leading silence."""
        duration = horizon([line], seconds, 0.22)
        sr = self.sample_rate
        signal = np.zeros(round(duration * sr), np.float32)
        player = player or Player()
        rng = np.random.default_rng([seed, 847])
        for phrase in self.phrases(
            line, seed=seed, player=player, detached=detached, chorus=chorus, variant=variant
        ):
            perform(signal, sr, self.voice, line.role, phrase, player, rng, self.a4_hz, variant)
        # Also taper a user-requested truncation within a phrase.
        n = min(len(signal) // 2, round(0.0025 * sr))
        if n > 1:
            edge = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
            signal[:n] *= edge
            signal[-n:] *= edge[::-1]
        return signal

    def choir(
        self,
        lines,
        *,
        counts=4,
        seconds=None,
        seed=23,
        room=None,
        variant="full",
        detached=False,
        unison=False,
    ):
        """Mix players with the orchestral stage. Counts may be scalar or keyed by role."""
        from .room import choir

        lines = tuple(lines)
        return choir(
            self, lines, counts, horizon(lines, seconds, 2.7), seed, room, variant, detached, unison
        )
