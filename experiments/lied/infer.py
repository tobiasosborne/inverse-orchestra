"""Public waveform reader. No reference loader or source metadata is used."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from experiments.singing import FPS, RATE

from .audio import prepare
from .decode import Settings, decode
from .network import VERSION, load
from .read import posterior

DEFAULT = Path("runs/lied/bank")
DIGEST = "c97be7217725451b643f57048612ffdacd4427bf4b6f99e6ba08fb9003b5e030"


@dataclass(frozen=True)
class Performance:
    """Nominal pitches and presence at 25 Hz, plus a disjoint list of sung notes.

    notes[i] gives onset and release in seconds, concert MIDI pitch and
    mean posterior support for that pitch. Zero in pitch denotes silence.
    """

    pitch: np.ndarray
    presence: np.ndarray
    notes: np.ndarray

    def validate(self, seconds):
        n = len(self.pitch)
        if (
            self.pitch.shape != (n,)
            or self.presence.shape != (n,)
            or not (0 < seconds and (n - 1) / FPS < seconds <= n / FPS)
            or self.notes.ndim != 2
            or self.notes.shape[1] != 4
            or not np.isfinite(self.notes).all()
            or not np.all((0 <= self.presence) & (self.presence <= 1))
        ):
            raise ValueError("Invalid performance support")
        times = np.arange(n) / FPS
        track = np.zeros(n)
        previous = 0.0
        for a, b, key, prob in self.notes:
            if not (
                previous <= a < b <= seconds
                and 1 <= key <= 127
                and key == int(key)
                and 0 <= prob <= 1
            ):
                raise ValueError("Invalid note or overlap")
            start, stop = np.searchsorted(times, [a, b])
            if start >= stop:
                raise ValueError("The note covers no decision frame")
            track[start:stop] = key
            previous = b
        if not np.array_equal(self.pitch, track):
            raise ValueError("Frame and event streams disagree")


class Singer:
    """Verify a local parameter bundle once. Reuse for any number of independent waves."""

    def __init__(self, folder=DEFAULT, digest=None, *, device="cpu"):
        folder = Path(folder)
        raw = (folder / "model.json").read_bytes()
        expected = DIGEST if digest is None else digest
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unverified singer manifest")
        config = json.loads(raw)
        if config["version"] != VERSION or config["rate"] != RATE or not config["models"]:
            raise ValueError("Incompatible singer manifest")
        self.device = device
        self.settings = Settings(**config["decoder"])
        models = []
        for filename, checksum in sorted(config["models"].items()):
            if Path(filename).name != filename or not filename.endswith(".npz"):
                raise ValueError("Expected a file name inside the model folder")
            models.append(load(folder / filename, checksum, device))
        self.models = tuple(models)

    def evidence(self, audio, sr):
        x, n = prepare(audio, sr)
        return posterior(self.models, x, n, self.device)

    def listen(self, audio, sr):
        result = self.evidence(audio, sr)
        return performance(result, self.settings, len(audio) / sr)


def performance(evidence, settings, seconds):
    pitch, notes = decode(evidence, settings, seconds)
    answer = Performance(pitch, np.clip(1 - evidence[0], 0, 1), notes)
    answer.validate(seconds)
    return answer


def listen(audio, sr, *, folder=DEFAULT, digest=None, device="cpu"):
    """Read a single mono or channels-last waveform."""
    return Singer(folder, digest, device=device).listen(audio, sr)
