"""Waveform-based checks of vowel shape, relative dynamics and periodic pitch motion."""

import hashlib
from functools import lru_cache

import numpy as np

from experiments.library import Note
from experiments.library import Player as OriginalPlayer
from symphony.performance.fallback import FallbackEngine
from symphony.performance.synth import _synthesize_envelope

from .analysis import RATE, measure
from .events import Line, Player, Tone
from .learn import DYNAMIC
from .voice import DYNAMICS, RANGE, VOWELS, hz, norm_db

METHODS = ("generic", "fixed", "pooled", "middle", "still", "light", "full")
PITCHES = range(RANGE[0], RANGE[1] + 1)
SECONDS = 2.2
SEED = 731
HARMONICS = 16


def n_partial(key):
    return min(HARMONICS, int(8500 / hz(key)))


def normalized(db, n):
    return norm_db(np.median(db[:, :n], axis=0)).clip(min=-45)


@lru_cache(maxsize=256)
def generic(key, velocity):
    env = FallbackEngine(sample_rate=RATE).trajectory(
        Note("soloist", key, 0.0, SECONDS, int(velocity)), OriginalPlayer("Voice")
    )
    return _synthesize_envelope(
        env, RATE, np.random.default_rng(SEED), np.random.default_rng(SEED + 1), noise_enabled=True
    )


def signature(y, key):
    """Treat the command as a pitch label, never as the frame-level F0 contour."""
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError("Invalid synthesized signal")
    obs = measure(y[round(0.18 * RATE) : round((SECONDS - 0.1) * RATE)], expected=key)
    close = np.abs(obs.pitch - key) < 1.9
    n = n_partial(key)
    out = np.full(HARMONICS + 4, np.nan)
    if close.sum() >= 4:
        out[:n] = normalized(obs.db[close], n)
    valid = np.abs(obs.motion[:, 0] - key) < 1.9
    if valid.any():
        out[-4:-2] = np.median(obs.motion[valid, 1:3], axis=0)
    out[-2:] = [close.sum(), obs.usable]
    return out


def forecast(bank, role, key, vowel, dynamic, *, receipts=False):
    velocity = DYNAMICS[dynamic]
    line = Line(role, [Tone(0.0, SECONDS, key, vowel, velocity)])
    waves = [
        generic(key, velocity)
        if arm == "generic"
        else bank.solo(line, seed=SEED, player=Player(vibrato_depth=0.15))
        if arm == "light"
        else bank.solo(line, seed=SEED, variant=arm)
        for arm in METHODS
    ]
    profiles = np.stack([signature(y, key) for y in waves])
    if not receipts:
        return profiles
    hashes = np.array(
        [hashlib.sha256(y.astype("<f4").tobytes()).hexdigest() for y in waves], dtype="S64"
    )
    return profiles, hashes


def groups(obs):
    index = np.rint(obs.anchor).astype(int)
    for k in sorted(set(index)):
        select = index == k
        if k in PITCHES and select.sum() >= 4:
            yield int(k), normalized(obs.db[select], n_partial(k))


def errors(target, pred):
    n = len(target)
    found = pred[:, :n]
    valid = np.isfinite(found).all(1)
    error = np.where(valid, np.mean(abs(found - target), axis=1), 45.0)
    return error, ~valid


def score(row, obs, query):
    role = row["role"]
    vowel = row["vowel"]
    dynamic = DYNAMIC.get(row["style"], 1)

    def responses(key):
        return query(role, key, vowel, dynamic)

    rows = []
    choices = []
    for key, target in groups(obs):
        if row["style"] in ("forte", "pp"):
            choices.append(
                np.stack([errors(target, query(role, key, v, dynamic))[0] for v in VOWELS])
            )

        error, fail = errors(target, responses(key))
        rows.append({"pitch": key, "error": error.tolist(), "failed": fail.tolist()})
    motion = []
    if row["exercise"] == "long_tones":
        for key, depth, rate, _ in obs.motion:
            p = round(key)
            if p not in PITCHES:
                continue
            ref = responses(p)
            forecasts = [
                None if not np.isfinite(d) else [float(d), float(q)] for d, q in ref[:, -4:-2]
            ]
            motion.append({"pitch": p, "depth": depth, "rate": rate, "forecasts": forecasts})
    if rows:
        result = np.mean([v["error"] for v in rows], axis=0)
    else:
        result = np.full(len(METHODS), 45.0)
    nearest = {}
    if choices:
        for i, k in enumerate(METHODS):
            nearest[k] = VOWELS[int(np.argmin(np.mean(choices, axis=0)[:, i]))]
    return {
        **row,
        "nearest": nearest,
        "harmonics": rows,
        "motion": motion,
        "usable": int(obs.usable),
        "active": int(obs.active),
        "error": dict(zip(METHODS, result.tolist(), strict=True)),
    }


def aggregate(rows):
    by_singer = {}
    for name in sorted({r["singer"] for r in rows}):
        records = [r for r in rows if r["singer"] == name]
        by_singer[name] = {k: float(np.mean([r["error"][k] for r in records])) for k in METHODS}
    return {
        "n": len(rows),
        "groups": sum(len(r["harmonics"]) for r in rows),
        "missing_files": sum(not r["harmonics"] for r in rows),
        "mean": {k: float(np.mean([s[k] for s in by_singer.values()])) for k in METHODS},
        "by_singer": by_singer,
        "wins": {k: sum(r["error"]["full"] < r["error"][k] for r in rows) for k in METHODS},
        "missing": {
            k: sum(y["failed"][i] for r in rows for y in r["harmonics"])
            for i, k in enumerate(METHODS)
        },
    }


def panels(rows):
    output = {}
    for name, types in (
        ("primary", ["pp", "forte"]),
        ("scales", ["slow_piano", "slow_forte"]),
        ("messa", ["messa"]),
        ("vibrato", ["vibrato"]),
        ("straight", ["straight"]),
    ):
        output[name] = aggregate([r for r in rows if r["style"] in types])
    return output


def gestures(rows):
    """Report depth errors, and rate errors only where both signals have vibration."""
    segments = [v for r in rows for v in r["motion"]]
    result = {"segments": len(segments), "vibrating": int(sum(s["depth"] >= 12 for s in segments))}
    for j, key in enumerate(METHODS):
        depth = []
        rate = []
        for s in segments:
            obs = s["forecasts"][j]
            if obs is None:
                continue
            depth.append(abs(obs[0] - s["depth"]))
            if s["depth"] >= 12 and obs[0] >= 10:
                rate.append(abs(obs[1] - s["rate"]))
        result[key] = {
            "depth": float(np.mean(depth)) if depth else None,
            "depth_n": len(depth),
            "rate": float(np.mean(rate)) if rate else None,
            "rate_n": len(rate),
        }
    return result
