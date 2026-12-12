"""Frozen player adjustments fitted from exposed partials in another passage."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.signal import stft

from inverse.ensemble import Library, Note, Player

from .audio import PARTIALS, SR, fundamental
from .inverse import oscillators
from .players import FAMILIES, track

LIB = Library(sample_rate=SR)
H = np.arange(1, PARTIALS + 1)
ARMS = ("shared", "same", "other", "shuffled", "tilt")


@dataclass(frozen=True)
class Adjustment:
    """One bounded spectral slope and small log-amplitude residuals in dB."""

    tilt: float = 0.0
    residual: tuple[float, ...] = (0.0,) * PARTIALS
    examples: int = 0
    support: tuple[int, ...] = (0,) * PARTIALS

    def __post_init__(self):
        if (
            not abs(self.tilt) <= 6
            or len(self.residual) != PARTIALS
            or not all(abs(v) <= 8 for v in self.residual)
        ):
            raise ValueError("Invalid spectral adjustment")
        object.__setattr__(self, "residual", tuple(self.residual))
        object.__setattr__(self, "support", tuple(self.support))


SHARED = Adjustment()


@lru_cache(maxsize=2048)
def profile(family, pitch, state):
    """Predict sustain shape without reading a note's observed spectrum."""
    player = Player(FAMILIES[family], tilt_db_per_octave=state.tilt, harmonic_db=state.residual)
    n = Note("probe", int(pitch), 0, 1.0, 80)
    _, body = LIB.profile(n, player, H, fundamental(pitch))
    out = body.copy()
    out[H * fundamental(pitch) >= SR * 0.46] = 0
    out /= max(1e-10, np.linalg.norm(out))
    out.setflags(write=False)
    return out


def exposed(n):
    # The front end saves square-root magnitudes. Magnitudes below
    # -45 dB relative to the strongest visible partial are unreliable.
    a = n.description
    amp = np.square(a["overtones"])
    mask = a["mask"] & (amp > amp.max() * 0.0056) & (H * fundamental(n.p) < SR * 0.46)
    return amp, mask


def residual_db(obs, estimate, mask):
    diff = 20 * np.log10(np.maximum(obs[mask], 1e-8) / np.maximum(estimate[mask], 1e-8))
    return np.clip(diff - np.median(diff), -18, 18)


def fit(notes, family):
    """Fit a robust tilt and shrink sparse harmonic deviations towards zero.

    Inputs are wave-derived proposals from a single calibration chair.
    No target, score, or raw pitch histogram is stored in this state.
    """
    slopes = []
    examples = []
    for n in notes:
        obs, mask = exposed(n)
        if n.strength < 0.70 or n.b - n.a < 0.18 or mask.sum() < 3:
            continue
        y = residual_db(obs, profile(family, n.p, SHARED), mask)
        x = np.log2(H[mask])
        x -= x.mean()
        slopes.append(float(x @ y / (x @ x + 0.1)))
        examples.append((n.p, obs, mask))
    count = len(examples)
    if count < 3:
        return Adjustment(examples=count)
    tilt = float(np.clip(np.median(slopes) * count / (count + 5), -6, 6))
    coarse = Adjustment(tilt=tilt)
    table = np.full((count, PARTIALS), np.nan)
    for i, (pitch, obs, mask) in enumerate(examples):
        table[i, mask] = residual_db(obs, profile(family, pitch, coarse), mask)
    support = np.isfinite(table).sum(axis=0)
    offsets = [
        float(np.clip(np.nanmedian(col) * k / (k + 6), -8, 8)) if k >= 2 else 0.0
        for col, k in zip(table.T, support)
    ]
    return Adjustment(tilt, tuple(offsets), count, tuple(map(int, support)))


def mismatch(n, family, state):
    obs, mask = exposed(n)
    if mask.sum() < 3:
        return 0.0
    err = residual_db(obs, profile(family, n.p, state), mask)
    # A robust Gaussian cost with a soft tail and bounded influence.
    return float(np.mean(np.sqrt(1 + (err / 6) ** 2) - 1) * min(3.0, mask.sum() / 2))


def solve(notes, families, probs, states):
    if len(states) != len(families):
        raise ValueError("Player count differs from roster")
    costs = np.asarray([[mismatch(n, f, s) for f, s in zip(families, states)] for n in notes])
    return track(notes, families, probs, [None] * len(families), acoustic_cost=costs)


def calibrate(notes, fs, probs):
    assigned = solve(notes, fs, probs, [SHARED] * len(fs))
    return [
        fit([n for j, n in enumerate(notes) if assigned.get(j) == i], f) for i, f in enumerate(fs)
    ]


def conditions(width, same, other):
    # Transfer the deviations, never the source family or pitch range.
    # Preserve chair order and leave absent calibration desks unadapted.
    def pad(states):
        return tuple(states[:width]) + (SHARED,) * max(0, width - len(states))

    local = pad(same)
    permutation = list(range(width))
    # Swap the violin pair, then the lower chairs. For trios use a cycle.
    if width % 2:
        permutation = permutation[1:] + permutation[:1]
    else:
        permutation = [i ^ 1 for i in permutation]
    return {
        "shared": (SHARED,) * width,
        "same": local,
        "other": pad(other),
        "shuffled": tuple(local[i] for i in permutation),
        "tilt": tuple(Adjustment(tilt=s.tilt) for s in local),
    }


def reconstruction(spec, notes, fs, assigned, states):
    """Two diagnostics with no test-time gain optimization.

    The dry rendering uses common note velocities and fixed oscillator
    phases. The demodulated rendering conditions on mixture phase and
    amplitude, and only uses the predicted shape to apportion collisions.
    """
    observed = spec.samples
    dry = np.zeros_like(observed)
    phase = np.zeros_like(observed)
    shape_errors = []
    for j, k in assigned.items():
        n = notes[j]
        family = fs[k]
        player = Player(
            FAMILIES[family], tilt_db_per_octave=states[k].tilt, harmonic_db=states[k].residual
        )
        phrase = Note(str(k), n.p, n.a, n.b - n.a, 80)
        x = LIB.tone(phrase, player)
        a = round(n.a * SR)
        count = min(len(x), len(dry) - a)
        if count > 0:
            dry[a : a + count] += x[:count]
        predicted = profile(family, n.p, states[k])
        a, b, signal = oscillators(spec, n, {"overtones": np.sqrt(predicted)})
        phase[a:b] += signal
        obs, mask = exposed(n)
        if mask.sum() >= 3:
            delta = residual_db(obs, predicted, mask)
            shape_errors.append(float(np.mean(abs(delta))))

    def losses(y):
        def nmse(a, b):
            return float(np.sum((a - b) ** 2) / max(1e-10, np.sum(a * a)))

        def spectrum(x):
            return abs(stft(x, SR, nperseg=1024, noverlap=512)[2])

        return {"pcm": nmse(observed, y), "spectrum": nmse(spectrum(observed), spectrum(y))}

    return {
        "phase": losses(phase),
        "dry": losses(dry),
        "profile_mae_db": float(np.mean(shape_errors)) if shape_errors else None,
        "profile_notes": len(shape_errors),
    }
