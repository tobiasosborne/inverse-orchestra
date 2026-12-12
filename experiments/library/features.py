"""Common units for fitting, scoring and playing a library voice."""

from dataclasses import dataclass

import numpy as np

VERSION = "iowa-v1"
VELOCITIES = np.array([44, 80, 116])
H = np.arange(1, 49)
LIMIT = 10600
NOISE_EDGES = np.array([65, 260, 550, 1100, 2200, 4000, 6800, LIMIT])
N_BANDS = len(NOISE_EDGES) - 1
CONTROL_NAMES = (
    "rise_s",
    "release_s",
    "sweep_cents",
    "vibrato_hz",
    "vibrato_cents",
    "flutter_db",
    "level_db",
    "decay_db_s",
)
STRINGS = ("Violin", "Viola", "Cello", "Double bass")
INSTRUMENTS = STRINGS + (
    "Flute",
    "Oboe",
    "Clarinet",
    "Bassoon",
    "Horn",
    "Trumpet",
    "Trombone",
    "Tuba",
)


def hz(pitch, a4_hz=440):
    return a4_hz * np.exp2((np.asarray(pitch) - 69) / 12)


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-3))


@dataclass
class Observations:
    pitch: np.ndarray
    dynamic: np.ndarray
    shape: np.ndarray
    noise: np.ndarray
    controls: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(**{name: archive[name] for name in cls.__annotations__})
